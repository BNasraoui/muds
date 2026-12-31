// Build like audit8.cpp. Isolate the projection launches without changing
// the production graph. Timings include all layers and vocabulary projection.
#define main micro_cli_main
#include "main.cpp"
#undef main

template<class F>
double time_ms(Micro &g, F run) {
    CUevent start, stop;
    cuda_check(cuEventCreate(&start, 0));
    cuda_check(cuEventCreate(&stop, 0));
    std::vector<float> samples;
    for (int i = 0; i < 12; ++i) {
        cuda_check(cuEventRecord(start, g.stream));
        run();
        cuda_check(g.status);
        cuda_check(cuEventRecord(stop, g.stream));
        cuda_check(cuEventSynchronize(stop));
        float ms;
        cuda_check(cuEventElapsedTime(&ms, start, stop));
        if (i) samples.push_back(ms);
    }
    cuEventDestroy(start);
    cuEventDestroy(stop);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}

size_t footprint(const Matrix &m) {
    if (!m.rows) return 0;
    size_t groups = size_t(m.rows) * m.blocks;
    return groups * (4*m.bits + (m.bits == 6 ? 4 : 2)) + (m.bits == 4 ? groups/2 : 0);
}

#ifndef MICRO_WIDE
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    Micro g(argv[1]);
    size_t bytes = 0;
    for (auto &m : g.weights) bytes += footprint(m);
    for (auto &m : g.tail) bytes += footprint(m);
    const auto handle = reinterpret_cast<uintptr_t>(&g);
    std::cout << "Checkpoint " << argv[1] << ", projection bytes " << bytes << '\n';
    for (int depth : {96, 512}) {
        g.rewind(0);
        g.predict(Tokens(depth, 42));
        for (int n : {1, 2, 4, 6, 8}) {
            if (n > 2 && !g.shape.untied) continue;
            Tokens ids(n, 42);
            auto full = time_ms(g, [&] {
                g.rewind(depth);
                if (g.shape.untied && n > 1) g.verify(ids);
                else g.predict(ids);
            });
            auto projections = time_ms(g, [&] {
                g.first = 0;
                for (size_t s = 0; s < g.weights.size(); ++s) {
                    if (!g.shape.untied && s+1 == g.weights.size()) g.first = n-1;
                    micro_project(handle, s);
                }
            });
            std::cout << "depth=" << depth << " batch=" << n << " full_ms=" << full
                      << " projection_ms=" << projections << " weight_GB/s=" << bytes/1e6/full
                      << " projection_GB/s=" << bytes/1e6/projections << std::endl;
        }
    }
}
#endif
