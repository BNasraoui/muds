// Exact CUDA kernel profiler (LD_PRELOAD) preserving all ggml-cuda internal fusions.
#include <ggml.h>
#include <ggml-backend.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

bool g_profiling = false;
long long g_launches = 0;
cudaEvent_t g_ev0 = nullptr, g_ev1 = nullptr;
std::map<std::string, double> g_k_ms;
std::map<std::string, int> g_k_cnt;

std::string kernel_name(const void * fn) {
    const char * name = nullptr;
    if (cudaFuncGetName(&name, fn) == cudaSuccess && name) {
        std::string s(name);
        if (s.size() > 72) s.resize(72);
        return s;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "fn_%p", fn);
    return buf;
}

void record_launch(const void * fn, cudaStream_t stream, auto && call) {
    g_launches++;
    if (!g_profiling) {
        call();
        return;
    }
    cudaEventRecord(g_ev0, stream);
    call();
    cudaEventRecord(g_ev1, stream);
    cudaEventSynchronize(g_ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, g_ev0, g_ev1);
    std::string k = kernel_name(fn);
    g_k_ms[k] += ms;
    g_k_cnt[k]++;
}
} // namespace

extern "C" cudaError_t cudaLaunchKernel(const void * fn, dim3 grid, dim3 block, void ** args, size_t sm, cudaStream_t stream) {
    using Fn = cudaError_t (*)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
    static auto orig = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "cudaLaunchKernel"));
    cudaError_t rc = cudaSuccess;
    record_launch(fn, stream, [&]{ rc = orig(fn, grid, block, args, sm, stream); });
    return rc;
}

extern "C" cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t * cfg, const void * fn, void ** args) {
    using Fn = cudaError_t (*)(const cudaLaunchConfig_t *, const void *, void **);
    static auto orig = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "cudaLaunchKernelExC"));
    cudaError_t rc = cudaSuccess;
    record_launch(fn, cfg ? cfg->stream : nullptr, [&]{ rc = orig(cfg, fn, args); });
    return rc;
}

extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, ggml_cgraph * g) {
    static auto orig = reinterpret_cast<decltype(&ggml_backend_graph_compute_async)>(
        dlsym(RTLD_NEXT, "ggml_backend_graph_compute_async"));
    if (std::strcmp(ggml_backend_name(backend), "CUDA0") != 0) return orig(backend, g);

    int n = ggml_graph_n_nodes(g);
    auto ** v = ggml_graph_nodes(g);
    int target_w = std::getenv("INK_PROF_W") ? std::stoi(std::getenv("INK_PROF_W")) : 1;
    bool prof_dspark = std::getenv("INK_PROF_DSPARK") && std::atoi(std::getenv("INK_PROF_DSPARK")) != 0;
    static int seen = 0;

    int W = 0;
    for (int i = 0; i < n; ++i) {
        if (v[i]->op == GGML_OP_MUL_MAT_ID) { W = int(v[i]->ne[2]); break; }
    }
    if (prof_dspark) {
        if (n < 50 || n > 1000 || seen >= 6) return orig(backend, g);
        // Only profile graphs after prompt inject (draft graphs have ~150-600 nodes)
        bool has_argmax = false;
        for (int i = 0; i < n; ++i) if (v[i]->op == GGML_OP_ARGMAX) { has_argmax = true; break; }
        if (!has_argmax) return orig(backend, g);
        W = target_w;
    } else {
        if (W != target_w || n < 500 || seen >= 3) return orig(backend, g);
    }
    seen++;

    if (seen == 1) return orig(backend, g); // warmup

    if (seen == 2) {
        cudaDeviceSynchronize();
        long long l0 = g_launches;
        auto t0 = Clock::now();
        auto rc = orig(backend, g);
        cudaDeviceSynchronize();
        double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::fprintf(stderr, "INK_WALL W=%d nodes=%d launches=%lld wall_ms=%.2f\n", W, n, g_launches - l0, wall_ms);
        return rc;
    }

    // seen == 3: profile every CUDA kernel launch with events!
    cudaEventCreate(&g_ev0);
    cudaEventCreate(&g_ev1);
    g_k_ms.clear();
    g_k_cnt.clear();
    g_profiling = true;
    auto rc = orig(backend, g);
    g_profiling = false;
    cudaDeviceSynchronize();
    cudaEventDestroy(g_ev0);
    cudaEventDestroy(g_ev1);

    std::vector<std::pair<double, std::string>> rows;
    double tot = 0.0;
    for (auto & kv : g_k_ms) { tot += kv.second; rows.push_back({kv.second, kv.first}); }
    std::sort(rows.rbegin(), rows.rend());
    std::fprintf(stderr, "INK_KERNELS W=%d total_kernel_ms=%.2f unique=%zu\n", W, tot, rows.size());
    for (int i = 0; i < int(rows.size()) && i < 18; ++i) {
        std::fprintf(stderr, "  %6.2f ms (%5.1f%%) x%4d  %s\n",
                     rows[i].first, 100.0 * rows[i].first / tot, g_k_cnt[rows[i].second], rows[i].second.c_str());
    }
    return rc;
}
