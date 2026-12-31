#pragma once
#include "moe_q3.h"

inline __m128i q4_groups(const unsigned char *input) {
    auto sums=micro_q3::load(input+260);
    return _mm_hadd_epi16(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1));
}

// Only for a private CPU input. Each sum spans 32 signed bytes and
// therefore fits in 16 bits, even at the most negative Q8_K code.
inline void q4_sums(unsigned char *input) {
    for (int b=0;b<3;b++,input+=292)
        _mm_storeu_si128(reinterpret_cast<__m128i *>(input+260),q4_groups(input));
}

// Share decoding of a Q4_K down-weight row across routed activations.
// Keep eight independent dot and four minimum correction accumulators
// per input so the final FP32 additions follow the AVX2 reference.
template<int N,bool prepared=false>
inline void q4_row(const void *row,const unsigned char *const *inputs,float *const *outputs,int r) {
    static_assert(N>=1 && N<=4);
    using namespace micro_q3;
    auto *w=static_cast<const unsigned char *>(row);
    __m256 acc[N]{};
    __m128 correction[N]{};
    for (int block=0;block<3;block++,w+=144) {
        // One load contains the two FP16 factors and all sixteen
        // six-bit fields. Construct scale and minimum bytes in parallel.
        auto header=_mm_loadu_si128(reinterpret_cast<const __m128i *>(w));
        auto factors=_mm_cvtph_ps(header);
        auto first=_mm_shuffle_epi32(header,_MM_SHUFFLE(2,2,1,1));
        auto last=_mm_shuffle_epi32(header,_MM_SHUFFLE(3,3,3,3));
        auto nibble=_mm_blend_epi16(last,_mm_srli_epi16(last,4),0xf0);
        auto rest=_mm_or_si128(_mm_and_si128(nibble,_mm_set1_epi8(15)),
                               _mm_and_si128(_mm_srli_epi16(first,2),_mm_set1_epi8(48)));
        auto fields=_mm_blend_epi16(_mm_and_si128(first,_mm_set1_epi8(63)),rest,0xcc);
        auto scales=_mm256_broadcastsi128_si256(fields);
        auto mins=_mm_cvtepu8_epi16(_mm_srli_si128(fields,8));
        __m256i dot[N]{};
        #pragma GCC unroll 8
        for (int j=0;j<8;j++) {
            auto packed=load(w+16+32*(j/2));
            auto q=_mm256_and_si256(_mm256_srli_epi16(packed,4*(j%2)),_mm256_set1_epi8(15));
            auto s=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x8000+j));
            for (int k=0;k<N;k++) {
                auto a=load(inputs[k]+block*292+4+32*j);
                auto pairs=_mm256_maddubs_epi16(q,a);
                dot[k]=_mm256_add_epi32(dot[k],_mm256_madd_epi16(pairs,s));
            }
        }
        float factor=_mm_cvtss_f32(factors),minimum=_mm_cvtss_f32(_mm_movehdup_ps(factors));
        for (int k=0;k<N;k++) {
            auto x=inputs[k]+block*292;
            auto groups=prepared?_mm_loadu_si128(reinterpret_cast<const __m128i *>(x+260)):q4_groups(x);
            auto bias=_mm_cvtepi32_ps(_mm_madd_epi16(mins,groups));
            float d;
            memcpy(&d,x,4);
            correction[k]=_mm_fmadd_ps(_mm_set1_ps(-d*minimum),bias,correction[k]);
            acc[k]=accumulate(acc[k],dot[k],factor,x);
        }
    }
    for (int k=0;k<N;k++) {
        auto c=correction[k];
        c=_mm_add_ps(c,_mm_movehl_ps(c,c));
        outputs[k][r]=reduce(acc[k])+_mm_cvtss_f32(_mm_add_ss(c,_mm_movehdup_ps(c)));
    }
}
