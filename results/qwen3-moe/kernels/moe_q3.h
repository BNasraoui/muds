#pragma once
#include <immintrin.h>
#include <cstring>

namespace micro_q3 {
inline __m256i load(const void *p) {
    return _mm256_loadu_si256(static_cast<const __m256i *>(p));
}

// The two halves of each vector use consecutive 16-value group scales.
// Put even scales in the low lane and odd scales in the high lane.
inline __m256i scales(const unsigned char *p) {
    auto low=_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
    auto top=_mm_loadu_si32(p+8);
    auto nibbles=_mm_and_si128(_mm_unpacklo_epi64(low,_mm_srli_epi16(low,4)),_mm_set1_epi8(15));
    auto hi=_mm_unpacklo_epi64(_mm_unpacklo_epi32(top,_mm_srli_epi16(top,2)),
                               _mm_unpacklo_epi32(_mm_srli_epi16(top,4),_mm_srli_epi16(top,6)));
    auto values=_mm_or_si128(nibbles,_mm_and_si128(_mm_slli_epi16(hi,4),_mm_set1_epi8(48)));
    auto sorted=_mm_shuffle_epi8(values,_mm_setr_epi8(0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15));
    return _mm256_cvtepi8_epi16(_mm_sub_epi8(sorted,_mm_set1_epi8(32)));
}

template<bool offset>
inline __m256i product(__m256i w,__m256i scale,const unsigned char *p) {
    // |x| is unsigned, including 128. Apply the sign to the small Q3 value.
    auto x=load(p);
    if constexpr (offset) {
        // The second madd is common to every token assigned to this row.
        auto correction=_mm256_maddubs_epi16(_mm256_set1_epi8(-128),w);
        auto pairs=_mm256_sub_epi16(_mm256_maddubs_epi16(x,w),correction);
        return _mm256_madd_epi16(pairs,scale);
    }
    auto pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(x),_mm256_sign_epi8(w,x));
    return _mm256_madd_epi16(pairs,scale);
}

inline __m256 accumulate(__m256 acc,__m256i dot,float d,const unsigned char *input) {
    float x;
    memcpy(&x,input,4);
    return _mm256_fmadd_ps(_mm256_set1_ps(d*x),_mm256_cvtepi32_ps(dot),acc);
}

inline float reduce(__m256 v) {
    auto a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_movehdup_ps(a)));
}
}

// Convert Q8_K codes from signed to offset binary once per input.
inline void q3_offset(const unsigned char *src,unsigned char *dst) {
    for (int b=0;b<8;b++,src+=292,dst+=292) {
        memcpy(dst,src,4);
        for (int j=4;j<260;j+=32) {
            auto v=_mm256_xor_si256(micro_q3::load(src+j),_mm256_set1_epi8(-128));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst+j),v);
        }
    }
}

// One original GGUF row, up to four independently quantized activations.
// Reuse unpacking across tokens without changing any floating-point sums.
template<int N,bool offset=false>
inline void q3_row(const void *row,const unsigned char *x,float *out,
                   const unsigned char *y=nullptr,float *other=nullptr,
                   const unsigned char *z=nullptr,float *third=nullptr,
                   const unsigned char *t=nullptr,float *fourth=nullptr) {
    static_assert(N>=1 && N<=4);
    using namespace micro_q3;
    auto a=_mm256_setzero_ps(),b=a,c=a,e=a;
    auto *w=static_cast<const unsigned char *>(row);
    for (int i=0;i<8;i++,w+=110,x+=292) {
        auto high=load(w);
        auto table=scales(w+96);
        auto first=_mm256_setzero_si256(),second=first,three=first,four=first;
        #pragma GCC unroll 8
        for (int j=0;j<8;j++) {
            auto low=load(w+32+32*(j/4));
            auto bits=_mm256_and_si256(_mm256_srli_epi16(low,2*(j%4)),_mm256_set1_epi8(3));
            auto sign=_mm256_andnot_si256(_mm256_srli_epi16(high,j),_mm256_set1_epi8(1));
            auto q=_mm256_sub_epi8(bits,_mm256_slli_epi16(sign,2));
            auto s=_mm256_shuffle_epi8(table,_mm256_set1_epi16(0x100+0x202*j));
            first=_mm256_add_epi32(first,product<offset>(q,s,x+4+j*32));
            if constexpr (N>=2) second=_mm256_add_epi32(second,product<offset>(q,s,y+4+j*32));
            if constexpr (N>=3) three=_mm256_add_epi32(three,product<offset>(q,s,z+4+j*32));
            if constexpr (N==4) four=_mm256_add_epi32(four,product<offset>(q,s,t+4+j*32));
        }
        unsigned short fp;
        memcpy(&fp,w+108,2);
        float d=_cvtsh_ss(fp);
        a=accumulate(a,first,d,x);
        if constexpr (N>=2) {
            b=accumulate(b,second,d,y);
            y+=292;
        }
        if constexpr (N>=3) {
            c=accumulate(c,three,d,z);
            z+=292;
        }
        if constexpr (N==4) {
            e=accumulate(e,four,d,t);
            t+=292;
        }
    }
    *out=reduce(a);
    if constexpr (N>=2) *other=reduce(b);
    if constexpr (N>=3) *third=reduce(c);
    if constexpr (N==4) *fourth=reduce(e);
}
