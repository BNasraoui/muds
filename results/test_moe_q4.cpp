#include "moe_q4.h"
#include <ggml-cpu.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    ggml_cpu_init();
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::mt19937 rng(1401);
    std::vector<unsigned char> weights(2048*432+1);
    alignas(32) unsigned char x[4][3*292];
    float values[768],ref,got[10];
    int checked=0;
    for (int trial=0;trial<12;trial++) {
        for (auto &v:weights) v=rng();
        for (size_t i=1;i<weights.size();i+=144) for (int j:{0,2}) {
            auto scale=ggml_fp32_to_fp16((int(rng()%2048)-1024)*.00001f);
            memcpy(&weights[i+j],&scale,2);
        }
        const unsigned char *inputs[4];
        float *outputs[4];
        for (int t=0;t<4;t++) {
            for (auto &v:values) v=trial?float(int(rng()%2048)-1024)/2048:0;
            if (trial==1) values[t]=t?1:-1;
            quant(values,x[t],768);
            inputs[t]=x[t];
        }
        for (int r=0;r<2048;r++) {
            auto *row=weights.data()+1+r*432;
            outputs[0]=got;
            q4_row<1>(row,inputs,outputs,0);
            for (int t=0;t<2;t++) outputs[t]=got+1+t;
            q4_row<2>(row,inputs,outputs,0);
            for (int t=0;t<4;t++) outputs[t]=got+3+t;
            q4_row<4>(row,inputs,outputs,0);
            for (int t=0;t<3;t++) outputs[t]=got+7+t;
            q4_row<3>(row,inputs,outputs,0);
            for (int t=0;t<10;t++) {
                dot(768,&ref,0,row,0,x[t<3?int(t==2):t>=7?t-7:t-3],0,1);
                if (memcmp(&ref,got+t,4)) {
                    fprintf(stderr,"Q4 trial %d row %d output %d: %a expected %a\n",trial,r,t,got[t],ref);
                    return 1;
                }
                checked++;
            }
        }
    }
    printf("%d exact AVX2 Q4_K outputs\n",checked);
}
