// Exercise Q8_K codes near the signed limits as well as the CPU quantizer.
#include "moe_bias.h"
#include <ggml-cpu.h>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

template<int n,bool bias>
[[gnu::noinline]] void screen(const unsigned char *w,const unsigned char x[][8*292],
                              const BiasInput *packed) {
    float out[4];
    auto begin=std::chrono::steady_clock::now();
    constexpr int count=16*4096;
    for (int i=0;i<count;i++) {
        auto row=w+880*(i%16);
        if constexpr (bias) bias_row<n>(row,packed,out,packed+1,out+1,packed+2,out+2,packed+3,out+3);
        else q3_row<n,(n>1)>(row,x[0],out,x[1],out+1,x[2],out+2,x[3],out+3);
        asm volatile(""::"m"(out):"memory");
    }
    auto elapsed=std::chrono::steady_clock::now()-begin;
    printf("%d %d %.3f ns/output\n",n,int(bias),std::chrono::duration<double,std::nano>(elapsed).count()/(n*count));
}

int main() {
    ggml_cpu_init();
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::mt19937 rng(347);
    std::vector<unsigned char> w(768*880+1);
    alignas(32) unsigned char x[4][8*292],offset[4][8*292];
    BiasInput inputs[4];
    int checked=0;
    for (int trial=0;trial<32;trial++) {
        for (auto &v:w) v=rng();
        for (size_t j=1;j<w.size();j+=110) {
            auto d=ggml_fp32_to_fp16((int(rng()%1024)-512)*1e-5f);
            memcpy(w.data()+j+108,&d,2);
        }
        for (int k=0;k<4;k++) {
            float a[2048];
            for (auto &v:a) v=trial?(int(rng()%4096)-2048)/2048.f:0;
            quant(a,x[k],2048);
            if (trial==1) for (int b=0;b<8;b++) memset(x[k]+292*b+4,k&1?127:128,256);
            inputs[k].pack(x[k]);
            q3_offset(x[k],offset[k]);
        }
        for (int r=0;r<768;r++) {
            auto row=w.data()+1+r*880;
            float results[7];
            bias_row<1>(row,inputs,results);
            bias_row<2>(row,inputs+1,results+2,inputs,results+1);
            bias_row<4>(row,inputs+2,results+5,inputs,results+3,inputs+3,results+6,inputs+1,results+4);
            for (int j=0;j<7;j++) {
                float ref;
                dot(2048,&ref,0,row,0,x[j>=3?j-3:int(j==2)],0,1);
                if (memcmp(&ref,results+j,4)) {
                    fprintf(stderr,"trial %d row %d output %d: %a expected %a\n",trial,r,j,results[j],ref);
                    return 1;
                }
                checked++;
            }
        }
    }
    printf("%d exact AVX2 Q3_K outputs\n",checked);
    for (int pass=0;pass<6;pass++) for (int j=0;j<2;j++) {
        if ((pass+j)%2) {
            screen<1,true>(w.data()+1,x,inputs);
            screen<2,true>(w.data()+1,x,inputs);
            screen<4,true>(w.data()+1,x,inputs);
        } else {
            screen<1,false>(w.data()+1,x,inputs);
            screen<2,false>(w.data()+1,offset,inputs);
            screen<4,false>(w.data()+1,offset,inputs);
        }
    }
}
