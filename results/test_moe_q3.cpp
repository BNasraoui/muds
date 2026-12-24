#include "moe_q3.h"
#include <ggml-cpu.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    ggml_cpu_init();
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::mt19937 rng(3768);
    std::vector<unsigned char> w(768*880+1);
    alignas(32) unsigned char input[4][8*292];
    float x[2048],ref,got[7];
    int checked=0;
    for (int trial=0;trial<32;trial++) {
        for (auto &v:w) v=rng();
        for (size_t i=1;i<w.size();i+=110) {
            auto scale=ggml_fp32_to_fp16((int(rng()%2048)-1024)*.00001f);
            memcpy(&w[i+108],&scale,2);
        }
        for (int t=0;t<4;t++) {
            for (float &v:x) v=trial?float(int(rng()%2048)-1024)/2048:0;
            x[t]=t?1:-1;
            quant(x,input[t],2048);
            if (trial==1) memset(input[t],0,sizeof(input[t]));
        }
        for (int r=0;r<768;r++) {
            auto *row=w.data()+1+r*880;
            q3_row<1>(row,input[0],got);
            q3_row<2>(row,input[0],got+1,input[1],got+2);
            q3_row<4>(row,input[0],got+3,input[1],got+4,input[2],got+5,input[3],got+6);
            for (int t=0;t<7;t++) {
                dot(2048,&ref,0,row,0,input[t<3?int(t==2):t-3],0,1);
                if (memcmp(&ref,got+t,4)) {
                    fprintf(stderr,"trial %d row %d output %d: %a expected %a\n",trial,r,t,got[t],ref);
                    return 1;
                }
                ++checked;
            }
        }
    }
    printf("%d exact AVX2 Q3_K outputs\n",checked);
}
