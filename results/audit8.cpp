#define main micro_cli_main
#include "main.cpp"
#undef main
#include <cstdint>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    Micro g(argv[1]);
    if (!g.shape.untied) {
        std::cerr << "Expected Qwen3-8B\n";
        return 2;
    }
    Weights ref(argv[1]);
    constexpr int stride = 12288 / 32;
    struct Quant { float scale[stride]; int8_t values[8][stride][4]; int sum[stride]; } q{};
    for (int b = 0; b < stride; ++b) {
        q.scale[b] = 1.f;
        for (int j = 0; j < 32; ++j) {
            q.values[j/4][b][j%4] = ((b*83+j*131+7) % 255) - 127;
            q.sum[b] += q.values[j/4][b][j%4];
        }
    }
    cuda_check(cuMemcpyHtoD(g.quant, &q, sizeof(q)));
    Vector expected(12288), device(151936);
    int checked = 0;
    double worst = 0;
    for (int slot = 0; slot <= 144; ++slot) {
        micro_project(reinterpret_cast<uintptr_t>(&g), slot);
        cuda_check(g.status);
        cuda_check(cuStreamSynchronize(g.stream));
        auto &m = g.weights[slot];
        auto ptr = slot == 144 ? g.scores : slot % 2 ? g.residual : g.scratch;
        int rows_written = m.rows + g.tail[slot].rows;
        cuda_check(cuMemcpyDtoH(device.data(), ptr, sizeof(float)*rows_written));
        int base = 0;
        constexpr int index[] = {0, 3, 4, 6, 7};
        for (int i = index[slot%4]; i < index[slot%4+1]; ++i) {
            auto *w = slot == 144 ? ref.output : ref.matrices[7*(slot/4)+i];
            const int rows = w->ne[1];
            auto convert = ggml_get_type_traits(w->type)->to_float;
            for (int k = 0; k <= 8; ++k) {
                int row = k*(rows-1)/8;
                convert(static_cast<char *>(w->data) + w->nb[1]*row, expected.data(), w->ne[0]);
                double sum = 0, scale = 0;
                for (int j=0; j<w->ne[0]; ++j) {
                    double v = double(expected[j])*q.values[j%32/4][j/32][j%4];
                    sum += v;
                    scale += std::abs(v);
                }
                double err = std::abs(device[base+row]-sum) / std::max(1e-12, scale);
                if (!std::isfinite(err) || err > 2e-6) {
                    std::cerr << w->name << " row " << row << " GPU " << device[base+row] << " CPU " << sum << '\n';
                    return 1;
                }
                worst = std::max(worst, err);
                ++checked;
            }
            base += rows;
            if (slot == 144) break;
        }
        if (base != rows_written) return 1;
    }
    std::cout << checked << " projection rows passed; max error / sum(abs(products)): " << worst << '\n';
    auto *emb = ref.matrices.back();
    for (int token : {0, 1, 4095, 65535, 100000, 151935}) {
        cuda_check(cuMemcpyHtoD(g.state+4, &token, 4));
        micro_embed(reinterpret_cast<uintptr_t>(&g));
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(device.data(), g.x, 4096*4));
        ggml_get_type_traits(emb->type)->to_float(static_cast<char *>(emb->data) + token*emb->nb[1],
                                                  expected.data(), 4096);
        if (!std::equal(expected.begin(), expected.begin()+4096, device.begin())) return 1;
    }
    std::cout << "6 embedding rows exact\n";
}
