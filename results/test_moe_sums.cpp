// Keep Q8_K input bytes, replacing the sixteen short sums on a private
// copy with the eight pair sums consumed by a Q4_K down projection.
#include "moe_q4.h"
#include <ggml-cpu.h>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

template<int n,bool packed>
[[gnu::noinline]] static void tile(const unsigned char *w,const unsigned char *const *inputs) {
    constexpr int repeats=8192;
    float y[4][16];
    float *dst[]={y[0],y[1],y[2],y[3]};
    auto begin=std::chrono::steady_clock::now();
    for (int i=0;i<repeats;i++) {
        for (int r=0;r<16;r++) q4_row<n,packed>(w+432*r,inputs,dst,r);
        asm volatile(""::"m"(y):"memory");
    }
    auto elapsed=std::chrono::steady_clock::now()-begin;
    printf("%d %d %.3f ns/output\n",n,int(packed),std::chrono::duration<double,std::nano>(elapsed).count()/(16*n*repeats));
}

int main() {
    ggml_cpu_init();
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::mt19937 rng(781);
    std::vector<unsigned char> w(2048*432+1);
    alignas(32) unsigned char x[4][3*292],copy[4][3*292];
    const unsigned char *raw[4],*packed[4];
    int checked=0;
    for (int trial=0;trial<16;trial++) {
        for (auto &v:w) v=rng();
        for (size_t j=1;j<w.size();j+=144) for (int offset:{0,2}) {
            auto d=ggml_fp32_to_fp16((int(rng()%1024)-512)*1e-5f);
            memcpy(w.data()+j+offset,&d,2);
        }
        for (int k=0;k<4;k++) {
            float a[768];
            for (auto &v:a) v=trial?(int(rng()%4096)-2048)/2048.f:0;
            if (trial==1) for (auto &v:a) v=k%2?-1.f:1.f;
            quant(a,x[k],768);
            memcpy(copy[k],x[k],sizeof(x[k]));
            q4_sums(copy[k]);
            raw[k]=x[k];
            packed[k]=copy[k];
        }
        for (int r=0;r<2048;r++) {
            auto row=w.data()+1+r*432;
            float y[7],*dst[]={y,y+1,y+2,y+3,y+4,y+5,y+6};
            q4_row<1,true>(row,packed,dst,0);
            q4_row<2,true>(row,packed,dst+1,0);
            q4_row<4,true>(row,packed,dst+3,0);
            for (int j=0;j<7;j++) {
                float ref;
                dot(768,&ref,0,row,0,x[j>=3?j-3:int(j==2)],0,1);
                if (memcmp(&ref,y+j,4)) {
                    fprintf(stderr,"trial %d row %d output %d: %a expected %a\n",trial,r,j,y[j],ref);
                    return 1;
                }
                checked++;
            }
        }
    }
    printf("%d exact AVX2 Q4_K outputs\n",checked);
    for (int pass=0;pass<6;pass++) for (int j=0;j<2;j++) {
        if ((pass+j)%2) {
            tile<1,true>(w.data()+1,packed);
            tile<2,true>(w.data()+1,packed);
            tile<4,true>(w.data()+1,packed);
        } else {
            tile<1,false>(w.data()+1,raw);
            tile<2,false>(w.data()+1,raw);
            tile<4,false>(w.data()+1,raw);
        }
    }
}
