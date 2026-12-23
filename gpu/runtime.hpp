#pragma once
#include <cuda.h>
#include <initializer_list>

extern "C" const unsigned char _binary_k1024_cubin_start[];
extern "C" const unsigned char _binary_k2048_cubin_start[];
extern "C" const unsigned char _binary_k2560_cubin_start[];
extern "C" const unsigned char _binary_k4096_cubin_start[];

static void cuda_check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char *msg = nullptr;
    cuGetErrorString(status, &msg);
    throw std::runtime_error(msg ? msg : "CUDA driver error");
}

// Own only our allocations. The primary context may also host llama.cpp.
struct Device {
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    CUmodule module = nullptr;
    CUgraphExec decode = nullptr;
    std::vector<CUdeviceptr> allocations;
    size_t bytes = 0;

    Device() = default;
    Device(const Device &) = delete;
    ~Device() {
        if (!context) return;
        cuCtxSetCurrent(context);
        if (stream) cuStreamSynchronize(stream);
        if (decode) cuGraphExecDestroy(decode);
        if (module) cuModuleUnload(module);
        for (auto p : allocations) cuMemFree(p);
        if (stream) cuStreamDestroy(stream);
        cuDevicePrimaryCtxRelease(0);
    }
    void open(int hidden) {
        cuda_check(cuInit(0));
        cuda_check(cuDevicePrimaryCtxRetain(&context, 0));
        cuda_check(cuCtxSetCurrent(context));
        cuda_check(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
        auto *binary = hidden == 1024 ? _binary_k1024_cubin_start :
                       hidden == 2048 ? _binary_k2048_cubin_start :
                       hidden == 2560 ? _binary_k2560_cubin_start : _binary_k4096_cubin_start;
        cuda_check(cuModuleLoadData(&module, binary));
    }
    CUdeviceptr alloc(size_t size, const void *src = nullptr) {
        CUdeviceptr p;
        cuda_check(cuMemAlloc(&p, size));
        allocations.push_back(p);
        bytes += size;
        if (src) cuda_check(cuMemcpyHtoD(p, src, size));
        return p;
    }
    CUfunction kernel(const char *name) {
        CUfunction fn;
        cuda_check(cuModuleGetFunction(&fn, module, name));
        return fn;
    }
};

struct Matrix {
    CUdeviceptr scales, words;
    int rows, blocks, bits;
};

struct Micro : Device {
    Shape shape{};
    std::vector<Matrix> weights, tail;
    Matrix embedding{};
    CUdeviceptr norm, phase, keys, values, state, x, residual, quant, scratch, scores, choices;
    CUfunction unpack, embed, rms, single, tiled, paired, rotate, attention, swiglu, shortlist, select;
    // Row count per warp for each token tile. Wider rows amortize activation
    // loads, but too many accumulators reduce occupancy on Pascal.
    struct Tile { int rows, tokens; };
    static constexpr Tile tiles[] = {{2,1}, {4,2}, {4,3}, {8,4}, {4,6}, {4,8}, {4,16}};
    CUfunction projections[3][17]{};
    bool verifying = false;
    CUfunction dual = nullptr;
    bool adaptive;
    float margin = 0;
    static constexpr int max_verify = 8;
    static constexpr int candidates = (vocab_size + 255) / 256;
    const int capacity;
    const size_t layer_bytes;
    int length = 0, count = 1, first = 0, token = -1;
    bool feedback = false;
    CUresult status = CUDA_SUCCESS;
    Vector logits; // only populated for differential checks

    // Before the first prompt, the key cache doubles as upload scratch.
    // Default-stream copies are ordered with the blocking compute stream.
    Matrix upload(std::initializer_list<const ggml_tensor *> parts) {
        const int blocks = (*parts.begin())->ne[0] / 32;
        const auto type = (*parts.begin())->type;
        int bits = type == GGML_TYPE_Q4_K ? 4 : type == GGML_TYPE_Q5_0 ? 5 :
                   type == GGML_TYPE_Q6_K ? 6 : 8;
        const auto convert = bits == 6 ? kernel("unpack_q6") :
                             bits == 4 ? kernel("unpack_q4") : unpack;
        // Count in 32-value groups. Q6_K stores eight groups per superblock.
        const int groups = ggml_blck_size(type) / 32;
        const int bytes_per_block = ggml_type_size(type);
        const int scale_bytes = bits == 6 ? 4 : 2;
        int rows = 0;
        for (auto *part : parts) {
            if (part->ne[0] != blocks * 32 || part->type != type)
                throw std::runtime_error("Projection format mismatch");
            rows += part->ne[1];
        }
        const int plane = rows * blocks;
        auto d = alloc(scale_bytes * plane);
        auto w = alloc(bits * 4 * plane + (bits == 4 ? plane/2 : 0));
        const int chunk = (shape.layers * layer_bytes / bytes_per_block * groups / 128) * 128;
        int offset = 0;
        for (auto *part : parts) {
            auto *raw = static_cast<const uint8_t *>(part->data);
            int remaining = part->ne[1] * blocks;
            if (remaining % 128) throw std::runtime_error("Unaligned weight tile");
            while (remaining) {
                int n = std::min(chunk, remaining);
                int transfer = n / groups * bytes_per_block;
                cuda_check(cuMemcpyHtoD(keys, raw, transfer));
                if (bits == 4)
                    launch(convert, n/128, 1, 128, keys, d+offset*2, w+offset*4, plane,
                           w+plane*16+offset/2);
                else
                    launch(convert, n/128, 1, 128, keys, d+offset*scale_bytes, w+offset*4, plane);
                cuda_check(status);
                offset += n;
                remaining -= n;
                raw += transfer;
            }
        }
        return {d, w, rows, blocks, bits};
    }

    explicit Micro(const char *path, bool adaptive_draft = false, int positions = context_len)
        : adaptive(adaptive_draft), capacity(positions), layer_bytes(positions * width * sizeof(float)) {
        if (capacity != context_len && capacity != long_context)
            throw std::runtime_error("Unsupported context size");
        Weights model(path, capacity);
        shape = model.shape;
        weights.resize(4 * shape.layers + 1);
        tail.resize(weights.size());
        open(shape.hidden);
        unpack = kernel("unpack");
        keys = alloc(shape.layers * layer_bytes);
        embed = kernel(model.matrices.back()->type == GGML_TYPE_Q4_K ? "embed_q4" : "embed");
        if (shape.untied) {
            for (int i = 0; i < 3; ++i) {
                std::string prefix = "q" + std::to_string(i+4) + "_";
                for (auto [r,t] : tiles)
                    projections[i][t] = kernel((prefix+std::to_string(r)+"x"+std::to_string(t)).c_str());
            }
        }
        rms = kernel("rms");
        single = kernel("single");
        if (shape.hidden == 1024) dual = kernel("dual");
        tiled = kernel("tiled");
        paired = kernel("paired");
        rotate = kernel(capacity == long_context ? "rotate_long" : "rotate");
        attention = kernel(capacity == long_context ? "attention_long" : "attention");
        swiglu = kernel("swiglu");
        shortlist = kernel("shortlist");
        select = kernel("select_token");
        {
            norm = alloc(model.norm.size() * 4, model.norm.data());
            phase = alloc(model.phase.size() * 4, model.phase.data());
            for (int l = 0; l < shape.layers; ++l) {
                auto *m = model.matrices.data() + 7 * l;
                if (m[2]->type == m[0]->type) {
                    weights[4*l] = upload({m[0], m[1], m[2]});
                } else {
                    weights[4*l] = upload({m[0], m[1]});
                    tail[4*l] = upload({m[2]});
                }
                weights[4*l+1] = upload({m[3]});
                weights[4*l+2] = upload({m[4], m[5]});
                weights[4*l+3] = upload({m[6]});
            }
            embedding = upload({model.matrices.back()});
            weights.back() = model.output ? upload({model.output}) : embedding;
        }
        values = alloc(shape.layers * layer_bytes);
        x = alloc(batch * shape.hidden * 4);
        residual = alloc(batch * shape.hidden * 4);
        scratch = alloc(batch * 2 * shape.ff * 4);
        size_t quant_bytes = batch * (shape.ff / 32) * (shape.untied ? 10 : 9) * 4;
        quant = alloc(quant_bytes);
        cuda_check(cuMemsetD8(quant, 0, quant_bytes));
        state = alloc((batch+1) * 4);
        const int predictions = shape.untied ? max_verify : 1;
        scores = alloc(predictions * vocab_size * 4);
        choices = alloc(predictions * candidates * 8);

        // All graph arguments are permanent device addresses. Only state[0:2]
        // changes between generated tokens: position and selected token ID.
        CUgraph graph = nullptr;
        cuda_check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        const auto ok = micro_forward(reinterpret_cast<uintptr_t>(this), 1, shape.layers);
        auto end = cuStreamEndCapture(stream, &graph);
        cuda_check(status);
        cuda_check(end);
        auto result = cuGraphInstantiate(&decode, graph, 0);
        cuGraphDestroy(graph);
        cuda_check(result);
        if (!ok) throw std::runtime_error("Blood graph capture failed");
    }

    // Defer driver errors until control returns from Blood. C++ exceptions
    // must never unwind through an extern service.
    template<class... Args>
    void launch(CUfunction fn, int gx, int gy, int threads, Args... args) {
        if (status != CUDA_SUCCESS) return;
        void *params[] = {&args...};
        status = cuLaunchKernel(fn, gx, gy, 1, threads, 1, 1, 0, stream, params, nullptr);
    }
    void rewind(int n) {
        if (n < 0 || n > length) throw std::runtime_error("Invalid prefix");
        length = n;
        feedback = false;
    }
    int read_token() {
        cuda_check(cuStreamSynchronize(stream));
        if (adaptive) {
            struct { int id; float gap; } prediction;
            cuda_check(cuMemcpyDtoH(&prediction, state+4, sizeof(prediction)));
            token = prediction.id;
            margin = prediction.gap;
        } else {
            cuda_check(cuMemcpyDtoH(&token, state+4, sizeof(token)));
        }
        if (token < 0 || token >= vocab_size) throw std::runtime_error("Invalid GPU token");
        feedback = true;
        return token;
    }
    int advance(int id) {
        if (!feedback || id != token || length >= capacity)
            throw std::runtime_error("Invalid GPU feedback");
        cuda_check(cuGraphLaunch(decode, stream));
        ++length;
        return read_token();
    }
    // Causal attention lets all proposed positions be checked in one pass.
    // The caller truncates KV at the first disagreement before continuing.
    Tokens verify(Input ids) {
        if (!shape.untied || ids.size() < 2 || ids.size() > max_verify ||
            ids.size() > size_t(capacity-length))
            throw std::runtime_error("Invalid verification batch");
        count = int(ids.size());
        first = 0;
        int input[max_verify+1] = {length};
        std::copy(ids.begin(), ids.end(), input+1);
        cuda_check(cuMemcpyHtoD(state, input, (count+1)*4));
        verifying = true;
        auto ok = micro_forward(reinterpret_cast<uintptr_t>(this), 1, shape.layers);
        verifying = false;
        cuda_check(status);
        if (!ok) throw std::runtime_error("Verification failed");
        Tokens result(count);
        cuda_check(cuMemcpyDtoH(result.data(), state+4, count*4));
        length += count;
        feedback = false;
        return result;
    }
    void project8(const Matrix &m, int n, int pitch, CUdeviceptr dst) {
        for (auto [r,t] : tiles) {
            if (t < n && t != 16) continue;
            launch(projections[m.bits-4][t], m.rows/(4*r), (n+t-1)/t, 128,
                   m.scales, m.words, quant, dst, m.blocks, m.rows, pitch, n);
            return;
        }
    }
    int predict(Input ids) {
        if (ids.empty() || ids.size() > size_t(capacity-length))
            throw std::runtime_error("Invalid input length");
        for (auto id : ids)
            if (id < 0 || id >= vocab_size) throw std::runtime_error("Invalid token ID");
        while (!ids.empty()) {
            count = std::min<int>(batch, ids.size());
            first = 0;
            int input[batch+1];
            input[0] = length;
            std::copy_n(ids.data(), count, input+1);
            // The blocking stream is ordered with the default-stream copy.
            cuda_check(cuMemcpyHtoD(state, input, (count+1)*4));
            ids = ids.subspan(count);
            if (count == 1) {
                cuda_check(cuGraphLaunch(decode, stream));
            } else {
                if (!micro_forward(reinterpret_cast<uintptr_t>(this), ids.empty(), shape.layers))
                    throw std::runtime_error("Blood prefill failed");
                cuda_check(status);
            }
            length += count;
        }
        return read_token();
    }
    const float *download() {
        logits.resize(vocab_size);
        cuda_check(cuMemcpyDtoH(logits.data(), scores, vocab_size * sizeof(float)));
        return logits.data();
    }
    const float *run(Input ids) {
        predict(ids);
        return download();
    }
};

extern "C" void micro_embed(uint64_t handle) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    auto &m = g.embedding;
    g.launch(g.embed, g.shape.hidden/256, g.count, 256, g.state, m.scales, m.words, g.x);
}
extern "C" void micro_last_token(uint64_t handle) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    if (!g.verifying) g.first = g.count - 1;
}
extern "C" void micro_rms(uint64_t handle, uint32_t slot, uint32_t add) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    const bool last = slot == 2u * g.shape.layers;
    const int index = last ? 0 : g.shape.hidden + (slot / 2) * g.shape.norm_stride()
                                           + (slot % 2) * (g.shape.hidden + 256);
    g.launch(g.rms, g.count-g.first, 1, 256, g.x, add ? g.residual : CUdeviceptr(0),
             g.norm + index*4, g.quant, g.first);
}
extern "C" void micro_project(uint64_t handle, uint32_t slot) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    auto &m = g.weights[slot];
    const int n = g.count-g.first;
    auto dst = slot == 4u*g.shape.layers ? g.scores : (slot % 2 ? g.residual : g.scratch);
    if (g.shape.untied) {
        const auto &v = g.tail[slot];
        int pitch = m.rows + v.rows;
        g.project8(m, n, pitch, dst);
        if (v.rows) g.project8(v, n, pitch, dst + m.rows*4);
    } else if (n > 8)
        g.launch(g.paired, m.rows / 8, (n+15)/16, 128,
                 m.scales, m.words, g.quant, dst, m.blocks, m.rows, n);
    else
        g.launch(n == 1 ? g.single : n == 2 && g.dual ? g.dual : g.tiled, m.rows / 8, 1, 256,
                 m.scales, m.words, g.quant, dst, m.blocks, m.rows, n);
}
extern "C" void micro_rotate_cache(uint64_t handle, uint32_t layer) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    g.launch(g.rotate, g.shape.heads+8, g.count, 64, g.state, g.scratch,
             g.norm + (2*g.shape.hidden + layer*g.shape.norm_stride())*4,
             g.phase, g.keys + layer*g.layer_bytes, g.values + layer*g.layer_bytes);
}
extern "C" void micro_attend(uint64_t handle, uint32_t layer) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    g.launch(g.attention, g.shape.heads, g.count-g.first, 256, g.state, g.scratch,
             g.keys + layer*g.layer_bytes, g.values + layer*g.layer_bytes, g.quant, g.first);
}
extern "C" void micro_swiglu(uint64_t handle) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    g.launch(g.swiglu, g.shape.ff/256, g.count-g.first, 256, g.scratch, g.quant);
}
extern "C" void micro_select(uint64_t handle) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    int n = g.count - g.first;
    g.launch(g.shortlist, g.candidates, n, 256, g.scores, g.choices);
    g.launch(g.select, 1, n, 256, g.choices, g.state, g.count, g.adaptive ? g.scores : CUdeviceptr(0));
}
