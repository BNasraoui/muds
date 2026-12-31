#pragma once
#include <immintrin.h>

// b8057 weights the eight routed outputs separately before summing
// them from left to right. Keep multiplication and addition distinct.
[[gnu::optimize("fp-contract=off")]]
inline void merge_experts(const float *x,const float *weights,float *out,int n) {
    unsigned saved=_mm_getcsr();
    _mm_setcsr(saved|_MM_FLUSH_ZERO_ON|_MM_DENORMALS_ZERO_ON);
    for (int t=0;t<n;t++,x+=8*2048,weights+=8,out+=2048) {
        __m256 w[8];
        for (int i=0;i<8;i++) w[i]=_mm256_set1_ps(weights[i]);
        for (int r=0;r<2048;r+=8) {
            auto sum=_mm256_mul_ps(_mm256_loadu_ps(x+r),w[0]);
            #pragma GCC unroll 7
            for (int i=1;i<8;i++)
                sum=_mm256_add_ps(sum,_mm256_mul_ps(_mm256_loadu_ps(x+2048*i+r),w[i]));
            _mm256_storeu_ps(out+r,sum);
        }
    }
    _mm_setcsr(saved);
}
