// Offline host screen for the GPU tail's Q4_K x Q8_1 reduction order.
#include "moe_q3.h"
#include <chrono>
#include <cstdio>
#include <omp.h>

namespace {
struct Words {
    __m256i a,z,ones;
    __m256 d;
    void prepare(const unsigned char *p) {
        auto x=micro_q3::load(p+4),y=micro_q3::load(p+76);
        a=_mm256_permute2x128_si256(x,y,0x20);
        z=_mm256_permute2x128_si256(x,y,0x31);
        auto unit=_mm256_set1_epi8(1);
        ones=_mm256_add_epi16(_mm256_maddubs_epi16(unit,a),_mm256_maddubs_epi16(unit,z));
        unsigned short lo,hi;
        memcpy(&lo,p,2);
        memcpy(&hi,p+72,2);
        d=_mm256_set_m128(_mm_set1_ps(_cvtsh_ss(hi)),_mm_set1_ps(_cvtsh_ss(lo)));
    }
};

struct Block {
    Words x[2][2];
    void prepare(const unsigned char *p) {
        for (int j=0;j<2;j++) for (int i=0;i<2;i++) x[j][i].prepare(p+(4*j+i)*36);
    }
    void partial(const unsigned char *w,__m256 (&v)[2]) const {
        auto h=_mm_loadu_si128(reinterpret_cast<const __m128i *>(w));
        auto f=_mm_cvtph_ps(h);
        auto d=_mm256_set1_ps(_mm_cvtss_f32(f));
        auto m=_mm256_set1_ps(_mm_cvtss_f32(_mm_movehdup_ps(f)));
        auto low=_mm_shuffle_epi32(h,_MM_SHUFFLE(2,2,1,1));
        auto high=_mm_shuffle_epi32(h,_MM_SHUFFLE(3,3,3,3));
        auto rest=_mm_blend_epi16(high,_mm_srli_epi16(high,4),0xf0);
        auto hi=_mm_or_si128(_mm_and_si128(rest,_mm_set1_epi8(15)),
                             _mm_and_si128(_mm_srli_epi16(low,2),_mm_set1_epi8(48)));
        auto fields=_mm256_broadcastsi128_si256(_mm_blend_epi16(_mm_and_si128(low,_mm_set1_epi8(63)),hi,0xcc));
        #pragma GCC unroll 2
        for (int j=0;j<2;j++) {
            auto u=micro_q3::load(w+16+64*j),t=micro_q3::load(w+48+64*j);
            auto lo=_mm256_permute2x128_si256(u,t,0x20);
            auto high_bits=_mm256_permute2x128_si256(u,t,0x31);
            auto sum=_mm256_setzero_ps(),bias=sum;
            #pragma GCC unroll 2
            for (int i=0;i<2;i++) {
                const auto &act=x[j][i];
                auto a=_mm256_and_si256(_mm256_srli_epi16(lo,4*i),_mm256_set1_epi8(15));
                auto z=_mm256_and_si256(_mm256_srli_epi16(high_bits,4*i),_mm256_set1_epi8(15));
                auto dot=_mm256_add_epi16(_mm256_maddubs_epi16(a,act.a),_mm256_maddubs_epi16(z,act.z));
                auto idx=_mm256_set_m128i(_mm_set1_epi16(0x8002+4*j+i),_mm_set1_epi16(0x8000+4*j+i));
                auto s=_mm256_shuffle_epi8(fields,idx);
                auto b=_mm256_shuffle_epi8(fields,_mm256_add_epi16(idx,_mm256_set1_epi16(8)));
                sum=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(dot,s)),act.d,sum);
                bias=_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(act.ones,b)),act.d,bias);
            }
            v[j]=_mm256_fmsub_ps(d,sum,_mm256_mul_ps(m,bias));
        }
    }
};
}

void cold_rows(const void *weights,const void *input,float *output,int n) {
    Block blocks[3];
    for (int i=0;i<3;i++) blocks[i].prepare(static_cast<const unsigned char *>(input)+8*36*i);
    auto w=static_cast<const unsigned char *>(weights);
    for (int r=0;r<n;r++,w+=432) {
        __m256 a[2],b[2],c[2];
        blocks[0].partial(w,a);
        blocks[2].partial(w+288,c);
        blocks[1].partial(w+144,b);
        for (int j=0;j<2;j++) a[j]=_mm256_add_ps(_mm256_add_ps(a[j],c[j]),b[j]);
        output[r]=micro_q3::reduce(_mm256_add_ps(a[0],a[1]));
    }
}

void cold_bench(const void *weights,const void *input,float *output) {
    // Best case: weights in LLC and prepared inputs on the CPU. Include
    // team dispatch, but not the GPU boundary or expert scheduling.
    for (int jobs:{1,2,4,8}) {
        constexpr int repeats=1000;
        auto start=std::chrono::steady_clock::now();
        for (int i=0;i<repeats;i++) {
            #pragma omp parallel num_threads(4)
            {
                int base=omp_get_thread_num()*512;
                for (int k=0;k<jobs;k++) {
                    int offset=k*2048+base;
                    cold_rows(static_cast<const unsigned char *>(weights)+offset*432,
                              static_cast<const unsigned char *>(input)+k*32*36,output+offset,512);
                }
            }
        }
        auto elapsed=std::chrono::steady_clock::now()-start;
        printf("%d cold downs %.2f us/group\n",jobs,
               std::chrono::duration<double,std::micro>(elapsed).count()/repeats);
    }
}
