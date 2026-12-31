// Calibration and evaluation harness for Inkling-2-Mini (inkling2_loop) on GTX 1070.
// Supports:
//   - eval: greedy JSONL evaluation (ids, text, eog, prefill_ns, decode_ns, gpu_free)
//   - calibrate: 3-pass peak-aware MoE activation capture (energy, maxsq, per-pass energy)
#include <llama.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static int64_t ns(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

struct CalState {
    static constexpr int N_PHYS = 24;
    static constexpr int CORE_START = 6;
    static constexpr int CORE_END = 18;
    static constexpr int N_CORE = CORE_END - CORE_START;
    static constexpr int N_EXP = 128;
    int n_ff = 1152;
    bool active = false;
    // energy[phys][exp][0] = count; [1..n_ff] = sum(situ^2)
    std::vector<float> energy;
    std::vector<float> maxsq;
    // pass_energy[pass][core_idx][exp][n_ff]
    std::vector<float> pass_energy;
    std::vector<int32_t> last_ids[48];
    int last_ntok[48]{};

    void init(int ff) {
        n_ff = ff;
        energy.assign(size_t(N_PHYS) * N_EXP * (n_ff + 1), 0.0f);
        maxsq.assign(size_t(N_PHYS) * N_EXP * n_ff, 0.0f);
        pass_energy.assign(size_t(3) * N_CORE * N_EXP * n_ff, 0.0f);
        active = true;
    }

    static int phys_layer(int il) {
        return il < N_PHYS ? il : CORE_START + (il - N_PHYS) % N_CORE;
    }
    static int pass_index(int il) {
        if (il < N_PHYS) return 0;
        return 1 + (il - N_PHYS) / N_CORE;
    }
};

static bool cal_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * st = static_cast<CalState *>(ud);
    if (!st || !st->active) return false;
    int il = -1;
    if (ask) {
        if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 && il >= 0 && il < 48) return true;
        if (std::sscanf(t->name, "ffn_moe_situ-%d", &il) == 1 && il >= 0 && il < 48) return true;
        return false;
    }
    if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 && il >= 0 && il < 48) {
        if (t->type != GGML_TYPE_I32 || t->ne[0] != 8) return true;
        int nt = int(t->ne[1]);
        st->last_ids[il].resize(size_t(nt) * 8);
        st->last_ntok[il] = nt;
        for (int i = 0; i < nt; ++i) {
            ggml_backend_tensor_get(t, st->last_ids[il].data() + i * 8, i * t->nb[1], 8 * sizeof(int32_t));
        }
        return true;
    }
    if (std::sscanf(t->name, "ffn_moe_situ-%d", &il) == 1 && il >= 0 && il < 48) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_ff || t->ne[1] != 8) return true;
        int nt = int(t->ne[2]);
        if (nt != st->last_ntok[il]) return true;
        int phys = CalState::phys_layer(il);
        int pass = CalState::pass_index(il);
        bool is_core = (phys >= CalState::CORE_START && phys < CalState::CORE_END);
        std::vector<float> buf(size_t(st->n_ff) * 8 * nt);
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        const int ff = st->n_ff;
        const int ff1 = ff + 1;
        for (int tok = 0; tok < nt; ++tok) {
            const int32_t * ids = st->last_ids[il].data() + tok * 8;
            for (int k = 0; k < 8; ++k) {
                int e = ids[k];
                if (e < 0 || e >= CalState::N_EXP) continue;
                const float * row = buf.data() + (size_t(tok) * 8 + k) * ff;
                float * er = st->energy.data() + (size_t(phys) * CalState::N_EXP + e) * ff1;
                float * mr = st->maxsq.data() + (size_t(phys) * CalState::N_EXP + e) * ff;
                float * pr = is_core
                    ? st->pass_energy.data() + ((size_t(pass) * CalState::N_CORE + (phys - CalState::CORE_START)) * CalState::N_EXP + e) * ff
                    : nullptr;
                er[0] += 1.0f;
                for (int c = 0; c < ff; ++c) {
                    float sq = row[c] * row[c];
                    er[1 + c] += sq;
                    if (sq > mr[c]) mr[c] = sq;
                    if (pr) pr[c] += sq;
                }
            }
        }
        return true;
    }
    return false;
}

struct DumpState {
    static constexpr int N_PHYS = 24;
    static constexpr int N_EXP = 128;
    int n_ff = 1152;
    bool active = false;
    int fds[N_PHYS];
    off_t written[N_PHYS]{};
    off_t advised[N_PHYS]{};
    std::vector<int32_t> last_ids[48];
    int last_ntok[48]{};
    std::vector<uint8_t> rec_buf;

    DumpState() { std::fill(fds, fds + N_PHYS, -1); }

    void init(int ff, const std::string & out_dir) {
        n_ff = ff;
        std::filesystem::create_directories(out_dir);
        for (int l = 0; l < N_PHYS; ++l) {
            char fn[64];
            std::snprintf(fn, sizeof(fn), "act_L%02d.bin", l);
            std::string p = out_dir + "/" + fn;
            fds[l] = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fds[l] < 0) throw std::runtime_error("Cannot open " + p);
            written[l] = 0;
            advised[l] = 0;
        }
        active = true;
    }

    void close_all() {
        for (int l = 0; l < N_PHYS; ++l) {
            if (fds[l] >= 0) {
                ::posix_fadvise(fds[l], 0, 0, POSIX_FADV_DONTNEED);
                ::close(fds[l]);
                fds[l] = -1;
            }
        }
    }

    ~DumpState() { close_all(); }
};

static bool dump_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * st = static_cast<DumpState *>(ud);
    if (!st || !st->active) return false;
    int il = -1;
    if (ask) {
        return (std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 ||
                std::sscanf(t->name, "ffn_moe_situ-%d", &il) == 1) && il >= 0 && il < 48;
    }
    if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 && il >= 0 && il < 48) {
        if (t->type != GGML_TYPE_I32 || t->ne[0] != 8) return true;
        int nt = int(t->ne[1]);
        st->last_ids[il].resize(size_t(nt) * 8);
        st->last_ntok[il] = nt;
        for (int i = 0; i < nt; ++i) {
            ggml_backend_tensor_get(t, st->last_ids[il].data() + i * 8, i * t->nb[1], 8 * sizeof(int32_t));
        }
        return true;
    }
    if (std::sscanf(t->name, "ffn_moe_situ-%d", &il) == 1 && il >= 0 && il < 48) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_ff || t->ne[1] != 8) return true;
        int nt = int(t->ne[2]);
        if (nt != st->last_ntok[il]) return true;
        int phys = CalState::phys_layer(il);
        const int ff = st->n_ff;
        std::vector<float> buf(size_t(ff) * 8 * nt);
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        // Record format per active expert: [int32_t exp_id][ggml_fp16_t act[ff]]
        const size_t rec_sz = sizeof(int32_t) + size_t(ff) * sizeof(ggml_fp16_t);
        st->rec_buf.resize(rec_sz * 8 * nt);
        size_t n_rec = 0;
        for (int tok = 0; tok < nt; ++tok) {
            const int32_t * ids = st->last_ids[il].data() + tok * 8;
            for (int k = 0; k < 8; ++k) {
                int32_t e = ids[k];
                if (e < 0 || e >= DumpState::N_EXP) continue;
                uint8_t * dst = st->rec_buf.data() + n_rec * rec_sz;
                std::memcpy(dst, &e, sizeof(int32_t));
                const float * row = buf.data() + (size_t(tok) * 8 + k) * ff;
                ggml_fp32_to_fp16_row(row, reinterpret_cast<ggml_fp16_t *>(dst + sizeof(int32_t)), ff);
                ++n_rec;
            }
        }
        size_t bytes = n_rec * rec_sz;
        const uint8_t * p = st->rec_buf.data();
        while (bytes > 0) {
            ssize_t w = ::write(st->fds[phys], p, bytes);
            if (w <= 0) throw std::runtime_error("write failed for act_L");
            p += w;
            bytes -= size_t(w);
            st->written[phys] += w;
        }
        // Periodically hint kernel to writeback and drop dumped pages from page cache
        if (st->written[phys] - st->advised[phys] >= 16 * 1024 * 1024) {
            ::sync_file_range(st->fds[phys], st->advised[phys], st->written[phys] - st->advised[phys], SYNC_FILE_RANGE_WRITE);
            if (st->advised[phys] > 0) {
                ::posix_fadvise(st->fds[phys], 0, st->advised[phys], POSIX_FADV_DONTNEED);
            }
            st->advised[phys] = st->written[phys];
        }
        return true;
    }
    return false;
}

struct CovState {
    static constexpr int N_PHYS = 24;
    static constexpr int CORE_START = 6;
    static constexpr int N_CORE = 12;
    static constexpr int N_EXP = 128;
    static constexpr int STAGE_MAX = 32;
    using ssyrk_fn = void (*)(int, int, int, int, int, float, const float *, int, float, float *, int);

    int n_ff = 1152;
    int lo = 0, hi = 0;
    bool active = false;
    void * dl = nullptr;
    ssyrk_fn ssyrk = nullptr;
    std::vector<std::vector<float>> cov;
    std::vector<float> cnt;
    std::vector<std::vector<float>> stage;
    std::vector<int> stage_n;
    std::vector<int32_t> last_ids[48];
    int last_ntok[48]{};

    void init(int ff, int l_lo, int l_hi) {
        n_ff = ff;
        lo = l_lo;
        hi = l_hi;
        const char * blas_so = std::getenv("INKLING_BLAS_SO");
        std::string so_path = blas_so ? blas_so
            : "../.venv/lib/python3.12/site-packages/scipy.libs/libscipy_openblas-5f890258.so";
        dl = dlopen(so_path.c_str(), RTLD_NOW);
        if (!dl) throw std::runtime_error(std::string("dlopen failed: ") + dlerror());
        ssyrk = reinterpret_cast<ssyrk_fn>(dlsym(dl, "scipy_cblas_ssyrk"));
        if (!ssyrk) throw std::runtime_error("dlsym scipy_cblas_ssyrk failed");
        int n_slots = (hi - lo) * N_EXP;
        cov.resize(n_slots);
        stage.resize(n_slots);
        for (int s = 0; s < n_slots; ++s) {
            cov[s].assign(size_t(n_ff) * n_ff, 0.0f);
            stage[s].resize(size_t(STAGE_MAX) * n_ff);
        }
        cnt.assign(n_slots, 0.0f);
        stage_n.assign(n_slots, 0);
        active = true;
    }

    void flush_slot(int slot) {
        int m = stage_n[slot];
        if (m <= 0) return;
        // CblasRowMajor=101, CblasUpper=121, CblasTrans=112: C += X^T * X
        ssyrk(101, 121, 112, n_ff, m, 1.0f, stage[slot].data(), n_ff, 1.0f, cov[slot].data(), n_ff);
        stage_n[slot] = 0;
    }

    void flush_all() {
        for (int s = 0; s < int(stage_n.size()); ++s) flush_slot(s);
    }

    ~CovState() {
        if (dl) dlclose(dl);
    }
};

static bool cov_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * st = static_cast<CovState *>(ud);
    if (!st || !st->active) return false;
    int il = -1;
    if (ask) {
        if ((std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 ||
             std::sscanf(t->name, "ffn_moe_situ-%d", &il) == 1) && il >= 0 && il < 48) {
            int phys = CalState::phys_layer(il);
            return phys >= st->lo && phys < st->hi;
        }
        return false;
    }
    if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 && il >= 0 && il < 48) {
        if (t->type != GGML_TYPE_I32 || t->ne[0] != 8) return true;
        int nt = int(t->ne[1]);
        st->last_ids[il].resize(size_t(nt) * 8);
        st->last_ntok[il] = nt;
        for (int i = 0; i < nt; ++i) {
            ggml_backend_tensor_get(t, st->last_ids[il].data() + i * 8, i * t->nb[1], 8 * sizeof(int32_t));
        }
        return true;
    }
    if (std::sscanf(t->name, "ffn_moe_situ-%d", &il) == 1 && il >= 0 && il < 48) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_ff || t->ne[1] != 8) return true;
        int nt = int(t->ne[2]);
        if (nt != st->last_ntok[il]) return true;
        int phys = CalState::phys_layer(il);
        if (phys < st->lo || phys >= st->hi) return true;
        const int ff = st->n_ff;
        std::vector<float> buf(size_t(ff) * 8 * nt);
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        for (int tok = 0; tok < nt; ++tok) {
            const int32_t * ids = st->last_ids[il].data() + tok * 8;
            for (int k = 0; k < 8; ++k) {
                int e = ids[k];
                if (e < 0 || e >= CovState::N_EXP) continue;
                int slot = (phys - st->lo) * CovState::N_EXP + e;
                int pos = st->stage_n[slot];
                const float * row = buf.data() + (size_t(tok) * 8 + k) * ff;
                std::memcpy(st->stage[slot].data() + size_t(pos) * ff, row, size_t(ff) * sizeof(float));
                st->stage_n[slot] = pos + 1;
                st->cnt[slot] += 1.0f;
                if (pos + 1 == CovState::STAGE_MAX) st->flush_slot(slot);
            }
        }
        return true;
    }
    return false;
}

struct ImatState {
    static constexpr int N_PHYS = 24;
    static constexpr int N_EXP = 128;
    int n_embd = 2304;
    bool active = false;
    // gu_exp[phys][exp][n_embd], gu_layer[phys][n_embd], cnt[phys][exp], lcnt[phys]
    std::vector<float> gu_exp;
    std::vector<float> gu_layer;
    std::vector<float> cnt;
    std::vector<float> lcnt;
    std::vector<float> last_x[48];
    int last_ntok[48]{};

    void init(int embd) {
        n_embd = embd;
        gu_exp.assign(size_t(N_PHYS) * N_EXP * n_embd, 0.0f);
        gu_layer.assign(size_t(N_PHYS) * n_embd, 0.0f);
        cnt.assign(size_t(N_PHYS) * N_EXP, 0.0f);
        lcnt.assign(size_t(N_PHYS), 0.0f);
        active = true;
    }
};

static bool imat_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * st = static_cast<ImatState *>(ud);
    if (!st || !st->active) return false;
    int il = -1;
    if (ask) {
        return (std::sscanf(t->name, "ffn_moe_logits-%d", &il) == 1 ||
                std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1) && il >= 0 && il < 48;
    }
    if (std::sscanf(t->name, "ffn_moe_logits-%d", &il) == 1 && il >= 0 && il < 48) {
        ggml_tensor * x = t->src[1];
        if (!x || x->type != GGML_TYPE_F32 || x->ne[0] != st->n_embd) return true;
        int nt = int(x->ne[1]);
        st->last_x[il].resize(size_t(nt) * st->n_embd);
        st->last_ntok[il] = nt;
        for (int i = 0; i < nt; ++i) {
            ggml_backend_tensor_get(x, st->last_x[il].data() + size_t(i) * st->n_embd, i * x->nb[1], size_t(st->n_embd) * sizeof(float));
        }
        return true;
    }
    if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 && il >= 0 && il < 48) {
        if (t->type != GGML_TYPE_I32 || t->ne[0] != 8) return true;
        int nt = int(t->ne[1]);
        if (nt != st->last_ntok[il]) return true;
        std::vector<int32_t> ids(size_t(nt) * 8);
        for (int i = 0; i < nt; ++i) {
            ggml_backend_tensor_get(t, ids.data() + i * 8, i * t->nb[1], 8 * sizeof(int32_t));
        }
        int phys = CalState::phys_layer(il);
        const int embd = st->n_embd;
        float * lrow = st->gu_layer.data() + size_t(phys) * embd;
        for (int tok = 0; tok < nt; ++tok) {
            const float * xrow = st->last_x[il].data() + size_t(tok) * embd;
            st->lcnt[phys] += 1.0f;
            for (int c = 0; c < embd; ++c) lrow[c] += xrow[c] * xrow[c];
            for (int k = 0; k < 8; ++k) {
                int e = ids[tok * 8 + k];
                if (e < 0 || e >= ImatState::N_EXP) continue;
                st->cnt[size_t(phys) * ImatState::N_EXP + e] += 1.0f;
                float * erow = st->gu_exp.data() + (size_t(phys) * ImatState::N_EXP + e) * embd;
                for (int c = 0; c < embd; ++c) erow[c] += xrow[c] * xrow[c];
            }
        }
        return true;
    }
    return false;
}

static std::string format_prompt(const std::string & prompt, bool thinking) {
    // Official Inkling 2 chat template: effort=0 for direct answers, 0.9 for thinking
    std::string effort = thinking ? "0.9" : "0";
    std::string s = "<|message_system|><|content_text|>Thinking effort level: " + effort +
                    "<|end_message|><|message_user|><|content_text|>" + prompt +
                    "<|end_message|><|message_model|>";
    s += thinking ? "<|content_thinking|>" : "<|content_text|>";
    return s;
}

int main(int argc, char ** argv) try {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s MODEL N_GPU_LAYERS eval|calibrate|cov|dump [OUT_DIR] [LO HI] [N_CTX]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    int ngl = std::stoi(argv[2]);
    std::string mode = argv[3];
    std::string out_dir = ((mode == "calibrate" || mode == "cov" || mode == "dump" || mode == "imatrix") && argc >= 5) ? argv[4] : "";
    int cov_lo = (mode == "cov" && argc >= 7) ? std::stoi(argv[5]) : 0;
    int cov_hi = (mode == "cov" && argc >= 7) ? std::stoi(argv[6]) : 0;
    int n_ctx = (mode == "cov" && argc >= 8) ? std::stoi(argv[7])
              : ((mode == "calibrate" || mode == "dump" || mode == "imatrix") && argc >= 6) ? std::stoi(argv[5])
              : (mode == "eval" && argc >= 5) ? std::stoi(argv[4]) : 2048;
    bool thinking = std::getenv("INKLING_THINK") && std::string(std::getenv("INKLING_THINK")) == "1";

    llama_backend_init();
    size_t free_before = 0, total_vram = 0;
    cudaMemGetInfo(&free_before, &total_vram);

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    // Keep token_embd on CPU if requested; optionally offload only N looped-core MoE layers to GPU
    // (each looped core layer L6..L17 runs 3x/token, giving 3x compute per GiB VRAM!)
    std::vector<std::string> pat_store;
    std::vector<llama_model_tensor_buft_override> overrides;
    if (std::getenv("INKLING_CPU_EMBD") && std::string(std::getenv("INKLING_CPU_EMBD")) == "1") {
        pat_store.push_back("token_embd\\.weight");
    }
    if (const char * cg = std::getenv("INKLING_CORE_GPU")) {
        int n_core_gpu = std::stoi(cg); // 0..12 core layers (6 .. 6+n_core_gpu-1) stay on GPU
        for (int l = 0; l < 24; ++l) {
            bool on_gpu = (l >= 6 && l < 6 + n_core_gpu);
            if (!on_gpu) {
                pat_store.push_back("blk\\." + std::to_string(l) + "\\.ffn_(gate_up|down)_exps\\.weight");
            }
        }
    }
    if (!pat_store.empty()) {
        for (const auto & s : pat_store) {
            overrides.push_back({s.c_str(), ggml_backend_cpu_buffer_type()});
        }
        overrides.push_back({nullptr, nullptr});
        mparams.tensor_buft_overrides = overrides.data();
    }

    auto * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) throw std::runtime_error("Failed to load model: " + model_path);
    const auto * vocab = llama_model_get_vocab(model);

    CalState cal;
    CovState cov;
    DumpState dump;
    ImatState imat;
    if (mode == "calibrate") {
        int ff = 1152;
        if (const char * ffs = std::getenv("INKLING_FF")) ff = std::stoi(ffs);
        cal.init(ff);
    } else if (mode == "cov") {
        int ff = 1152;
        if (const char * ffs = std::getenv("INKLING_FF")) ff = std::stoi(ffs);
        if (cov_lo < 0 || cov_hi <= cov_lo || cov_hi > CovState::N_PHYS) {
            throw std::runtime_error("Invalid cov layer range");
        }
        cov.init(ff, cov_lo, cov_hi);
    } else if (mode == "dump") {
        int ff = 1152;
        if (const char * ffs = std::getenv("INKLING_FF")) ff = std::stoi(ffs);
        dump.init(ff, out_dir);
    } else if (mode == "imatrix") {
        imat.init(llama_model_n_embd(model));
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    int ubatch = std::getenv("INKLING_UBATCH") ? std::stoi(std::getenv("INKLING_UBATCH")) : 64;
    cparams.n_batch = std::max(ubatch, 256);
    cparams.n_ubatch = ubatch;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (mode == "calibrate") {
        cparams.cb_eval = cal_cb;
        cparams.cb_eval_user_data = &cal;
    } else if (mode == "cov") {
        cparams.cb_eval = cov_cb;
        cparams.cb_eval_user_data = &cov;
    } else if (mode == "dump") {
        cparams.cb_eval = dump_cb;
        cparams.cb_eval_user_data = &dump;
    } else if (mode == "imatrix") {
        cparams.cb_eval = imat_cb;
        cparams.cb_eval_user_data = &imat;
    }

    auto * ctx = llama_init_from_model(model, cparams);
    if (!ctx) throw std::runtime_error("Failed to init context");

    size_t free_ready = 0;
    cudaMemGetInfo(&free_ready, &total_vram);
    Json hdr = {
        {"target", model_path},
        {"ngl", ngl},
        {"mode", mode},
        {"n_ctx", n_ctx},
        {"n_params", llama_model_n_params(model)},
        {"n_layer", llama_model_n_layer(model)},
        {"gpu_free_before", free_before},
        {"gpu_free_ready", free_ready},
        {"gpu_total", total_vram},
    };
    std::cout << hdr << std::endl;

    auto * sampler = llama_sampler_init_greedy();
    llama_token end_msg_tok = -1;
    {
        std::vector<llama_token> tmp(8);
        int nt = llama_tokenize(vocab, "<|end_message|>", 15, tmp.data(), int(tmp.size()), false, true);
        if (nt == 1) end_msg_tok = tmp[0];
    }

    std::string line;
    int req_idx = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        ++req_idx;
        Json req = Json::parse(line);
        std::string task = req.at("task");
        std::string prompt = req.at("prompt");
        int cap = req.value("cap", 128);
        bool raw = req.value("raw", false);
        std::string formatted = raw ? prompt : format_prompt(prompt, thinking);

        llama_memory_clear(llama_get_memory(ctx), true);
        auto t0 = Clock::now();
        std::vector<llama_token> input(formatted.size() + 32);
        int n_in = llama_tokenize(vocab, formatted.c_str(), int(formatted.size()), input.data(), int(input.size()), true, true);
        if (n_in <= 0) throw std::runtime_error("Tokenize failed");
        input.resize(n_in);
        auto t_tok = Clock::now();

        // Prefill in chunks of cparams.n_batch
        for (int off = 0; off < n_in; off += int(cparams.n_batch)) {
            int chunk = std::min(int(cparams.n_batch), n_in - off);
            auto batch = llama_batch_get_one(input.data() + off, chunk);
            if (llama_decode(ctx, batch) != 0) throw std::runtime_error("Prefill failed");
        }
        llama_token first = llama_sampler_sample(sampler, ctx, -1);
        auto t_pre = Clock::now();

        std::vector<llama_token> ids{first};
        bool stopped = llama_vocab_is_eog(vocab, first) || (!thinking && first == end_msg_tok);
        while (int(ids.size()) < cap && !stopped) {
            llama_token tok = ids.back();
            auto batch = llama_batch_get_one(&tok, 1);
            if (llama_decode(ctx, batch) != 0) throw std::runtime_error("Decode failed");
            llama_token nxt = llama_sampler_sample(sampler, ctx, -1);
            ids.push_back(nxt);
            if (llama_vocab_is_eog(vocab, nxt) || (!thinking && nxt == end_msg_tok)) stopped = true;
        }
        auto t_dec = Clock::now();

        std::string text;
        for (auto id : ids) {
            if (llama_vocab_is_eog(vocab, id) || (!thinking && id == end_msg_tok)) break;
            char buf[2048];
            int len = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
            if (len > 0) text.append(buf, len);
        }
        auto t_ren = Clock::now();

        Json row = {
            {"task", task},
            {"input", n_in},
            {"ids", ids},
            {"text", text},
            {"eog", stopped},
            {"tokenize_ns", ns(t_tok - t0)},
            {"prefill_ns", ns(t_pre - t_tok)},
            {"decode_ns", ns(t_dec - t_pre)},
            {"render_ns", ns(t_ren - t_dec)},
        };
        std::cout << row << std::endl;
        if ((mode == "dump" || mode == "imatrix") && (req_idx % 20 == 0 || req_idx == 1)) {
            std::fprintf(stderr, "%s progress: %d prompts (last prefill %.2fs, %d tok)\n", mode.c_str(), req_idx, double(ns(t_pre - t_tok)) / 1e9, n_in);
        }
    }

    if (mode == "dump") {
        dump.close_all();
        std::fprintf(stderr, "Finished dumping 24 layers to %s\n", out_dir.c_str());
    } else if (mode == "imatrix" && !out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
        auto write_vec = [&](const std::string & fn, const std::vector<float> & v) {
            std::string p = out_dir + "/" + fn;
            FILE * f = std::fopen(p.c_str(), "wb");
            if (!f) throw std::runtime_error("Cannot write " + p);
            std::fwrite(v.data(), sizeof(float), v.size(), f);
            std::fclose(f);
        };
        write_vec("gu_exp_imat.f32", imat.gu_exp);
        write_vec("gu_layer_imat.f32", imat.gu_layer);
        write_vec("gu_cnt.f32", imat.cnt);
        write_vec("gu_lcnt.f32", imat.lcnt);
        std::fprintf(stderr, "Wrote per-expert gate_up imatrix arrays to %s\n", out_dir.c_str());
    } else if (mode == "calibrate" && !out_dir.empty()) {
        std::filesystem::create_directories(out_dir);
        auto write_vec = [&](const std::string & fn, const std::vector<float> & v) {
            std::string p = out_dir + "/" + fn;
            FILE * f = std::fopen(p.c_str(), "wb");
            if (!f) throw std::runtime_error("Cannot write " + p);
            std::fwrite(v.data(), sizeof(float), v.size(), f);
            std::fclose(f);
        };
        write_vec("energy.f32", cal.energy);
        write_vec("maxsq.f32", cal.maxsq);
        write_vec("pass_energy.f32", cal.pass_energy);
        std::fprintf(stderr, "Wrote 3-pass calibration arrays to %s\n", out_dir.c_str());
    } else if (mode == "cov" && !out_dir.empty()) {
        cov.flush_all();
        std::filesystem::create_directories(out_dir);
        const int ff = cov.n_ff;
        const size_t n_tri = size_t(ff) * (ff + 1) / 2;
        std::vector<float> tri(n_tri);
        for (int l = cov.lo; l < cov.hi; ++l) {
            char fn[64];
            std::snprintf(fn, sizeof(fn), "cov_L%02d.f32", l);
            std::string p = out_dir + "/" + fn;
            FILE * f = std::fopen(p.c_str(), "wb");
            if (!f) throw std::runtime_error("Cannot write " + p);
            for (int e = 0; e < CovState::N_EXP; ++e) {
                int slot = (l - cov.lo) * CovState::N_EXP + e;
                const float * mat = cov.cov[slot].data();
                size_t k = 0;
                for (int r = 0; r < ff; ++r) {
                    const float * row = mat + size_t(r) * ff + r;
                    int len = ff - r;
                    std::memcpy(tri.data() + k, row, size_t(len) * sizeof(float));
                    k += len;
                }
                std::fwrite(tri.data(), sizeof(float), n_tri, f);
            }
            std::fclose(f);
            std::snprintf(fn, sizeof(fn), "cnt_L%02d.f32", l);
            p = out_dir + "/" + fn;
            f = std::fopen(p.c_str(), "wb");
            if (!f) throw std::runtime_error("Cannot write " + p);
            std::fwrite(cov.cnt.data() + size_t(l - cov.lo) * CovState::N_EXP, sizeof(float), CovState::N_EXP, f);
            std::fclose(f);
            std::fprintf(stderr, "Wrote cov_L%02d.f32 (%.1f MB)\n", l, double(n_tri) * CovState::N_EXP * 4.0 / (1024.0 * 1024.0));
        }
    }

    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
}
