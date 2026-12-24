// Exercise the real GTX path and compare against the installed AVX2 backend.
#include "moe_split_gpu.h"
#include <ggml-cpu.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    ggml_cpu_init();
    std::mt19937 rng(590);
    auto cpu=ggml_get_type_traits_cpu(GGML_TYPE_Q3_K);
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::vector<unsigned char> weights(3*768*880);
    for (auto &v:weights) v=rng();
    for (size_t i=0;i<weights.size();i+=110) {
        auto scale=ggml_fp32_to_fp16((int(rng()%1024)-512)*.00001f);
        memcpy(weights.data()+i+108,&scale,2);
    }
    auto *gpu=split_create(3);
    for (int i=0;i<3;i++) split_upload(gpu,i,weights.data()+768*880*i);
    size_t compared=0;
    for (int n:{1,7,35,128}) {
        auto *batch=split_batch(gpu);
        float x[2048];
        for (int i=0;i<n;i++) {
            for (float &v:x) v=i?float(int(rng()%2048)-1024)/4096:0;
            if (!i && n>1) x[4]=-1;
            quant(x,batch->input[i],2048);
        }
        for (int j=0;j<n*8;j++) batch->jobs[j]={int(rng()%3),j/8};
        split_start(gpu,n,8*n);
        auto *out=split_finish(gpu);
        for (int j=0;j<n*8;j++) for (int r=0;r<768;r++) {
            float ref;
            cpu->vec_dot(2048,&ref,0,weights.data()+(batch->jobs[j].slot*768+r)*880,0,
                         batch->input[j/8],0,1);
            if (memcmp(&out[j*768+r],&ref,4)) {
                fprintf(stderr,"Mismatch n=%d job=%d row=%d %a versus %a\n",n,j,r,out[j*768+r],ref);
                return 1;
            }
            compared++;
        }
    }
    split_destroy(gpu);
    printf("%zu bitwise identical Q3_K outputs\n",compared);
}
