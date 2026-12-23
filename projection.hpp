// CPU projection backend for forward.blood. The model is immutable during
// inference. GGML provides activation quantization in the model's Q8_0 format.
#pragma once
#include <ggml-cpu.h>
#include <immintrin.h>
#include <array>
#include <cassert>
#include <cstdint>

constexpr int batch = 64, width = 1024, vocab_size = 151936, context_len = 1024;
static std::array<const ggml_tensor *, 197> matrices;
static bool ggml_dots = false;

struct Block {
    uint16_t scale;
    int8_t v[32];
};
static_assert(sizeof(Block) == 34);

inline float sum8(__m256 x) {
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// Accumulate N tokens at once so the weight block and its scale are loaded once.
template <int N>
inline void project(const Block *w, const Block *x, int blocks, float *dst, int stride) {
    __m256 acc[N] = {};
    for (int b = 0; b < blocks; ++b) {
        const __m256i a = _mm256_loadu_si256((const __m256i *)w[b].v);
        const __m256i mag = _mm256_abs_epi8(a);
        const float scale = _cvtsh_ss(w[b].scale);
        for (int j = 0; j < N; ++j) {
            const auto &v = x[j * blocks + b];
            const __m256i q = _mm256_loadu_si256((const __m256i *)v.v);
            const __m256i pair = _mm256_maddubs_epi16(mag, _mm256_sign_epi8(q, a));
            const auto dots = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));
            const auto factor = _mm256_set1_ps(scale * _cvtsh_ss(v.scale));
            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots), factor, acc[j]);
        }
    }
    for (int j = 0; j < N; ++j)
        dst[j * stride] = sum8(acc[j]);
}

extern "C" void qwen_mul(uint64_t slot, const float *x, size_t nx, float *y, size_t ny, uint64_t n) {
    const ggml_tensor *m = matrices.at(slot);
    const int cols = m->ne[0], rows = m->ne[1], blocks = cols / 32;
    assert(n <= batch && nx >= n * cols && ny >= n * rows && cols <= 3072);
    const auto *w = static_cast<const Block *>(m->data);
    alignas(64) Block input[batch * 3072 / 32];
    const auto *traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    traits->from_float(x, input, n * cols);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const Block *row = w + r * blocks;
        unsigned j = 0;
        if (ggml_dots) {
            for (; j < n; ++j)
                traits->vec_dot(cols, y + r + j * rows, 0, row, 0, input + j * blocks, 0, 1);
            continue;
        }
        for (; j + 4 <= n; j += 4)
            project<4>(row, input + j * blocks, blocks, y + r + j * rows, rows);
        for (; j < n; ++j)
            project<1>(row, input + j * blocks, blocks, y + r + j * rows, rows);
    }
}
