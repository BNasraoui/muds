#pragma once
#include "moe_q3.h"

// Read Q3_K as unsigned 0..7. Restore its -4 offset on each pair
// before applying the weight scale. The correction depends only on x.
struct BiasInput {
    struct Group {
        __m256i x,correction;
    } groups[8][8];
    float scale[8];

    void pack(const unsigned char *src) {
        for (int b=0;b<8;b++,src+=292) {
            memcpy(scale+b,src,4);
            for (int j=0;j<8;j++) {
                auto &g=groups[b][j];
                g.x=micro_q3::load(src+4+32*j);
                g.correction=_mm256_maddubs_epi16(_mm256_set1_epi8(4),g.x);
            }
        }
    }
};

template<int n>
inline void bias_row(const void *row,const BiasInput *x,float *out,
                     const BiasInput *y=nullptr,float *second=nullptr,
                     const BiasInput *z=nullptr,float *third=nullptr,
                     const BiasInput *t=nullptr,float *fourth=nullptr) {
    using namespace micro_q3;
    static_assert(n==1 || n==2 || n==4);
    auto *w=static_cast<const unsigned char *>(row);
    const BiasInput *inputs[]={x,y,z,t};
    float *outputs[]={out,second,third,fourth};
    __m256 acc[n]{};
    for (int b=0;b<8;b++,w+=110) {
        auto high=load(w);
        auto table=scales(w+96);
        __m256i dots[n]{};
        #pragma GCC unroll 8
        for (int j=0;j<8;j++) {
            auto low=load(w+32+32*(j/4));
            auto bits=_mm256_and_si256(_mm256_srli_epi16(low,2*(j%4)),_mm256_set1_epi8(3));
            auto top=j<2?_mm256_slli_epi16(high,2-j):_mm256_srli_epi16(high,j-2);
            auto q=_mm256_or_si256(bits,_mm256_and_si256(top,_mm256_set1_epi8(4)));
            auto s=_mm256_shuffle_epi8(table,_mm256_set1_epi16(0x100+0x202*j));
            for (int k=0;k<n;k++) {
                const auto &g=inputs[k]->groups[b][j];
                auto p=_mm256_sub_epi16(_mm256_maddubs_epi16(q,g.x),g.correction);
                dots[k]=_mm256_add_epi32(dots[k],_mm256_madd_epi16(p,s));
            }
        }
        unsigned short fp;
        memcpy(&fp,w+108,2);
        float d=_cvtsh_ss(fp);
        for (int k=0;k<n;k++)
            acc[k]=_mm256_fmadd_ps(_mm256_set1_ps(d*inputs[k]->scale[b]),_mm256_cvtepi32_ps(dots[k]),acc[k]);
    }
    for (int k=0;k<n;k++) *outputs[k]=reduce(acc[k]);
}
