#pragma once
#include <cuda_fp16.h>
#include <cfloat>
#include <cstring>

namespace micro_attention {
constexpr char symbol[]="_Z15flash_attn_tileILi128ELi128ELi1ELi8ELb0EEvPKcS1_S1_S1_S1_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil";

struct Work {
    const float *query;
    const __half *key,*value,*mask;
    float *out;
    float2 *meta;
    float scale;
    int tokens;
    bool layout;

    bool supports(dim3 grid) const {
        return layout && query && key && value && mask && out && meta && grid.x==1 && grid.z==4 &&
               grid.y>1 && grid.y<=32 && grid.y*64==unsigned(tokens);
    }
};

template<class T> T get(void *p) {
    T v;
    memcpy(&v,p,sizeof(v));
    return v;
}

// The b8057 launch passes byte strides separately from element counts.
inline Work decode(void **args) {
    auto dim=[&](int i){return get<int>(args[i]);};
    bool layout=!get<void *>(args[4]) && !get<void *>(args[5]) && get<float>(args[9])==0 &&
        get<float>(args[13])==0 && dim(14)==128 && get<uint3>(args[15]).z==1 &&
        dim(16)==32 && dim(17)==1 && dim(19)==512 && dim(21)==128 && dim(23)==4 &&
        dim(24)==1 && dim(25)==1024 && dim(26)==256 && dim(28)==1024 && dim(29)==256 &&
        dim(32)==1 && dim(33)==1;
    return {get<const float *>(args[0]),get<const __half *>(args[1]),get<const __half *>(args[2]),
            get<const __half *>(args[3]),get<float *>(args[6]),get<float2 *>(args[7]),
            get<float>(args[8]),dim(22),layout};
}

// One warp per query head. Each lane folds rows lane and lane+32 in
// parallel, retaining the serial FP32 FMA chain within each row. The
// original combine operation still consumes one partial per 64 positions.
template<int heads>
__global__ void tile(Work work) {
    const int t=threadIdx.x,lane=t%32,warp=t/32;
    int head=blockIdx.x*heads+warp,bank=head/8;
    int start=blockIdx.y*64,index=head*gridDim.y+blockIdx.y;
    float *out=work.out+index*128+4*lane;
    float m0=__half2float(work.mask[start+lane]),m1=__half2float(work.mask[start+lane+32]);
    if (__all_sync(0xffffffff,m0==-INFINITY && m1==-INFINITY)) {
        if (!lane) work.meta[index]=make_float2(-FLT_MAX/2,0);
        *reinterpret_cast<float4 *>(out)=make_float4(0,0,0,0);
        return;
    }
    __shared__ float query[heads][128];
    __shared__ __half2 keys[64][65];
    __shared__ float prob[heads][64];
    #pragma unroll
    for (int j=lane;j<128;j+=32) query[warp][j]=__fmul_rn(work.query[head*128+j],work.scale);
    #pragma unroll
    for (int i=t;i<64*64;i+=heads*32) {
        int row=i/64;
        auto p=work.key+(start+row)*512+bank*128;
        keys[row][i%64]=reinterpret_cast<const __half2 *>(p)[i%64];
    }
    __syncthreads();
    float a=0,b=0;
    #pragma unroll 16
    for (int j=0;j<64;j++) {
        auto x=__half22float2(keys[lane][j]),y=__half22float2(keys[lane+32][j]);
        float q=query[warp][2*j],r=query[warp][2*j+1];
        a=__fmaf_rn(x.y,r,__fmaf_rn(x.x,q,a));
        b=__fmaf_rn(y.y,r,__fmaf_rn(y.x,q,b));
    }
    a+=m0;
    b+=m1;
    float peak=fmaxf(a,b)+3.f*0.6931f;
    for (int i=16;i;i>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,i));
    float u=expf(a-peak),v=expf(b-peak),sum=u+v;
    prob[warp][lane]=u;
    prob[warp][lane+32]=v;
    for (int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,i);
    if (!lane) work.meta[index]=make_float2(peak,sum);
    __syncwarp();
    float4 dst=make_float4(0,0,0,0);
    #pragma unroll 16
    for (int i=0;i<64;i++) {
        auto p=reinterpret_cast<const __half2 *>(work.value+(start+i)*512+bank*128+4*lane);
        float2 x=__half22float2(p[0]),y=__half22float2(p[1]);
        float w=prob[warp][i];
        dst.x=__fmaf_rn(w,x.x,dst.x);
        dst.y=__fmaf_rn(w,x.y,dst.y);
        dst.z=__fmaf_rn(w,y.x,dst.z);
        dst.w=__fmaf_rn(w,y.y,dst.w);
    }
    *reinterpret_cast<float4 *>(out)=dst;
}

inline void run(Work work,int mode,cudaStream_t stream) {
    int blocks=work.tokens/64;
    if (mode==1) tile<2><<<dim3(16,blocks),64,0,stream>>>(work);
    else if (mode==2) tile<4><<<dim3(8,blocks),128,0,stream>>>(work);
    else tile<8><<<dim3(4,blocks),256,0,stream>>>(work);
}
}
