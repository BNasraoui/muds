// GTX 1070 projection-only experiment. No transformer dependencies between
// matrices: all use the same synthetic activation, truncated to input width.
#include <cuda.h>
#include <nvrtc.h>
#include <gguf.h>
#include <ggml.h>
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstring>
#include <iostream>
#include <vector>

static void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char *s = "CUDA error";
    cuGetErrorString(status, &s);
    throw std::runtime_error(s);
}
static void check(nvrtcResult status) {
    if (status != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(status));
}

const char *source = R"cuda(
// One warp per output, one lane per Q8 block. Pack each set of four
// signed bytes in its own plane so a warp reads contiguous words.
extern "C" __global__ void project(const unsigned short *scale, const int *w,
                                  const int *x, float *y, int blocks, int plane) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i >> 5, lane = i & 31;
    float sum = 0;
    for (int b = lane; b < blocks; b += 32) {
        int index = row * blocks + b;
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot)
                : "r"(w[index+j*plane]), "r"(x[b+j*96]), "r"(dot));
        float d;
        asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(scale[index]));
        sum += (float)dot * d;
    }
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    if (lane == 0) y[row] = sum;
}
)cuda";

static CUdeviceptr alloc(size_t n, const void *data = nullptr) {
    CUdeviceptr p;
    check(cuMemAlloc(&p, n));
    if (data) check(cuMemcpyHtoD(p, data, n));
    return p;
}
struct Matrix {
    CUdeviceptr scale, w, y;
    int rows, blocks, plane;
};
int main(int argc, char **argv) try {
    if (argc != 2) throw std::runtime_error("Expected one GGUF path");
    check(cuInit(0));
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx, 0));
    check(cuCtxSetCurrent(ctx));
    CUstream stream;
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    nvrtcProgram prog;
    check(nvrtcCreateProgram(&prog, source, "project.cu", 0, nullptr, nullptr));
    const char *flags[] = {"--gpu-architecture=compute_61"};
    auto status = nvrtcCompileProgram(prog, 1, flags);
    size_t n;
    check(nvrtcGetProgramLogSize(prog, &n));
    std::vector<char> log(n);
    check(nvrtcGetProgramLog(prog, log.data()));
    std::cerr << log.data();
    check(status);
    check(nvrtcGetPTXSize(prog, &n));
    std::vector<char> ptx(n);
    check(nvrtcGetPTX(prog, ptx.data()));
    check(nvrtcDestroyProgram(&prog));
    CUmodule module;
    CUfunction fn;
    check(cuModuleLoadData(&module, ptx.data()));
    check(cuModuleGetFunction(&fn, module, "project"));

    ggml_context *data = nullptr;
    auto *file = gguf_init_from_file(argv[1], {false, &data});
    if (!file) throw std::runtime_error("Cannot read model");
    std::vector<int8_t> x(3072), packed_x(3072);
    for (int i = 0; i < 3072; ++i) {
        x[i] = (i * 73 + 97) % 255 - 127;
        packed_x[(i % 32 / 4 * 96 + i / 32) * 4 + i % 4] = x[i];
    }
    auto input = alloc(x.size(), packed_x.data());
    std::vector<Matrix> matrices;
    std::vector<std::pair<size_t,double>> reference;
    size_t rows = 0, weight_bytes = 0;
    for (auto *t = ggml_get_first_tensor(data); t; t = ggml_get_next_tensor(data, t)) {
        if (t->type != GGML_TYPE_Q8_0) continue;
        int r = t->ne[1], b = t->ne[0] / 32;
        if (r % 8 || b < 32 || b > 96 || t->ne[0] % 32 || ggml_nbytes(t) != size_t(r)*b*34)
            throw std::runtime_error("Unexpected matrix layout");
        auto *raw = static_cast<const int8_t *>(t->data);
        std::vector<uint16_t> scales(r*b);
        std::vector<int> planes(8*r*b);
        for (int i = 0; i < r*b; ++i) {
            std::memcpy(&scales[i], raw + 34*i, 2);
            for (int j = 0; j < 8; ++j)
                std::memcpy(&planes[j*r*b+i], raw + 34*i + 2 + j*4, 4);
        }
        for (int row : {0, r/2, r-1}) {
            double sum = 0;
            for (int k = 0; k < b; ++k) {
                int dot = 0;
                for (int j = 0; j < 32; ++j)
                    dot += raw[(row*b+k)*34+2+j] * x[k*32+j];
                sum += ggml_fp16_to_fp32(scales[row*b+k]) * double(dot);
            }
            reference.emplace_back(rows+row, sum);
        }
        matrices.push_back({alloc(scales.size()*2, scales.data()), alloc(planes.size()*4, planes.data()),
                            alloc(r*4), r, b, r*b});
        rows += r;
        weight_bytes += ggml_nbytes(t);
    }
    gguf_free(file);
    ggml_free(data);
    if (matrices.size() != 197) throw std::runtime_error("Expected Qwen3-0.6B Q8_0");
    auto submit = [&] {
        for (auto &m : matrices) {
            void *args[] = {&m.scale, &m.w, &input, &m.y, &m.blocks, &m.plane};
            check(cuLaunchKernel(fn, m.rows/8,1,1, 256,1,1, 0,stream,args,nullptr));
        }
    };
    auto read = [&] {
        std::vector<float> output(rows);
        size_t offset = 0;
        check(cuStreamSynchronize(stream));
        for (auto &m : matrices) {
            check(cuMemcpyDtoH(output.data()+offset, m.y, m.rows*4));
            check(cuMemsetD32(m.y, 0x7fc00000, m.rows));
            offset += m.rows;
        }
        check(cuCtxSynchronize());
        return output;
    };
    submit();
    auto direct = read();
    CUgraph graph;
    CUgraphExec replay;
    check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    submit();
    check(cuStreamEndCapture(stream, &graph));
    check(cuGraphInstantiate(&replay, graph, 0));
    check(cuGraphLaunch(replay, stream));
    auto captured = read();
    double err = 0, total = 0;
    for (auto [i, y] : reference) {
        err += std::abs(direct[i]-y);
        total += std::abs(y);
    }
    if (direct != captured || !(err < 1e-5 * total)) throw std::runtime_error("Output mismatch");
    using Clock = std::chrono::steady_clock;
    std::vector<double> samples[2];
    for (int rep = -5; rep < 11; ++rep) {
        for (int j = 0; j < 2; ++j) {
            int mode = (rep+j+6)%2;
            auto start = Clock::now();
            for (int pass = 0; pass < 10; ++pass) {
                if (mode) check(cuGraphLaunch(replay, stream));
                else submit();
                check(cuStreamSynchronize(stream));
            }
            if (rep >= 0)
                samples[mode].push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count()/10);
        }
    }
    std::cout << nlohmann::json{{"matrices",matrices.size()}, {"weight_bytes",weight_bytes},
        {"rows",rows}, {"checked_rows",reference.size()}, {"relative_l1_error",err/total},
        {"identical",direct==captured}, {"stream_ms",samples[0]}, {"graph_ms",samples[1]}} << '\n';
    check(cuGraphExecDestroy(replay));
    check(cuGraphDestroy(graph));
    check(cuStreamDestroy(stream));
    check(cuModuleUnload(module));
    check(cuDevicePrimaryCtxRelease(0));
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
