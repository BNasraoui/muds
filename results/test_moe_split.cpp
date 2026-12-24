// Exercise the real GTX path and compare against the installed AVX2 backend.
#include "moe_split_gpu.h"
#include <ggml-cpu.h>
#include <cuda_runtime_api.h>
#include <limits>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool down_test(SplitGPU *gpu,std::mt19937 &rng,bool five) {
    auto type=five?GGML_TYPE_Q5_K:GGML_TYPE_Q4_K;
    auto dot=ggml_get_type_traits_cpu(type)->vec_dot;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    int stride=ggml_row_size(type,768);
    std::vector<unsigned char> weights(3*2048*stride);
    for (auto &v:weights) v=rng();
    for (size_t i=0;i<weights.size();i+=stride/3) {
        for (int j:{0,2}) {
            auto scale=ggml_fp32_to_fp16((int(rng()%1024)-512)*.00001f);
            memcpy(weights.data()+i+j,&scale,2);
        }
    }
    auto *batch=down_batch(gpu);
    const void *matrices[3];
    for (int i=0;i<3;i++) matrices[i]=weights.data()+2048*stride*i;
    int layer=five?2:25;
    size_t compared=0;
    for (int jobs:{1,3,8,129,384,385,768,1024}) {
        int first=jobs==1024?10:3;
        // Immediately reuse the upload buffer, then run without a host
        // fence. The result must use the most recently staged slots.
        const void *reversed[]={matrices[2],matrices[0],matrices[1]};
        down_upload(gpu,layer,first,reversed,3,true);
        down_upload(gpu,layer,first,matrices,3,true);
        if (jobs==129 || jobs==768) {
            down_wait(gpu);
            for (int i=0;i<3;i++) refresh_down(gpu,layer,3+i,reversed[i]);
            refresh_commit(gpu);
            for (int i=0;i<3;i++) refresh_down(gpu,layer,3+i,matrices[i]);
            refresh_commit(gpu);
        }
        for (int j=0;j<jobs;j++) {
            float x[768];
            for (float &v:x) v=j?float(int(rng()%2048)-1024)/4096:0;
            if (jobs==1) x[767]=-1;
            quant(x,batch->jobs[j].input,768);
            batch->jobs[j].slot=first+rng()%3;
        }
        down_start(gpu,layer,jobs,true);
        auto *out=split_finish(gpu);
        for (int j=0;j<jobs;j++) for (int r=0;r<2048;r++) {
            float ref;
            auto &job=batch->jobs[j];
            dot(768,&ref,0,weights.data()+((job.slot-first)*2048+r)*stride,0,job.input,0,1);
            if (memcmp(&out[j*2048+r],&ref,4)) {
                fprintf(stderr,"Q%d_K mismatch n=%d job=%d row=%d %a versus %a\n",
                        five?5:4,jobs,j,r,out[j*2048+r],ref);
                return false;
            }
            compared++;
        }
    }
    printf("%zu bitwise identical Q%d_K down outputs\n",compared,five?5:4);
    return true;
}

static bool greedy_test(SplitGPU *gpu,std::mt19937 &rng) {
    float *device;
    constexpr int vocab=151936;
    if (cudaMalloc(reinterpret_cast<void **>(&device),vocab*sizeof(float))!=cudaSuccess) return false;
    int tests=0;
    for (int n:{1,31,32,33,255,256,257,8193,vocab}) {
        std::vector<float> logits(n);
        for (int trial=0;trial<16;trial++) {
            for (auto &x:logits) x=float(int(rng()%256)-128);
            if (trial==0) std::fill(logits.begin(),logits.end(),-std::numeric_limits<float>::infinity());
            if (trial==1) logits.back()=256;
            if (trial==2 && n>1024) logits[31]=logits[1024]=512;
            if (trial==3) logits[0]=std::numeric_limits<float>::quiet_NaN();
            if (trial==4) logits[n/2]=std::numeric_limits<float>::quiet_NaN();
            int best=0;
            for (int i=1;i<n;i++) if (logits[i]>logits[best]) best=i;
            if (cudaMemcpy(device,logits.data(),n*sizeof(float),cudaMemcpyHostToDevice)!=cudaSuccess) return false;
            // Pageable input may only be staged when cudaMemcpy returns.
            // The reducer runs on a separate nonblocking stream.
            if (cudaStreamSynchronize(nullptr)!=cudaSuccess) return false;
            int got=split_argmax(gpu,device,n);
            if (got!=best) {
                fprintf(stderr,"Argmax n=%d trial=%d: %d != %d\n",n,trial,got,best);
                return false;
            }
            tests++;
        }
    }
    printf("%d exact greedy reductions\n",tests);
    return cudaFree(device)==cudaSuccess;
}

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
    auto *gpu=split_create(3,true,13);
#ifdef MICRO_SMALL_RESULT
    if (split_result_bytes(gpu)!=3*1024*1024) return 1;
#endif
#ifdef MICRO_PLANES
    if (!split_uses_planes(gpu)) return 1;
#endif
    refresh_reserve(gpu);
    for (int i=0;i<3;i++) split_upload(gpu,i,weights.data()+768*880*i);
    size_t compared=0;
    for (int n:{2,1,7,35,128}) {
        auto *batch=split_batch(gpu);
        const void *latest[]={weights.data(),weights.data()+768*880,weights.data()+2*768*880};
        const void *old[]={latest[2],latest[0],latest[1]};
        if (n!=2) {
            // Keep the first slot from the fixed upload as a guard
            // against a transpose overwriting its neighbour.
            split_prefetch(gpu,1,old,2);
            split_prefetch(gpu,1,latest+1,2);
        }
        if (n==35 || n==128) {
            split_wait(gpu);
            refresh_pair(gpu,1,old);
            refresh_commit(gpu);
            refresh_pair(gpu,1,latest+1);
            refresh_commit(gpu);
        }
        float x[2048];
        for (int i=0;i<n;i++) {
            for (float &v:x) v=i?float(int(rng()%2048)-1024)/4096:0;
            if (!i && n>1) x[4]=-1;
            quant(x,batch->input[i],2048);
        }
        for (int j=0;j<n*8;j++) batch->jobs[j]={int(rng()%3),j/8};
        split_start(gpu,n,8*n,n!=2);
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
    printf("%zu bitwise identical Q3_K outputs\n",compared);
    if (!down_test(gpu,rng,false) || !down_test(gpu,rng,true)) return 1;
    if (!greedy_test(gpu,rng)) return 1;
    split_destroy(gpu);
}
