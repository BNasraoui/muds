#pragma once

// Match the b8057 AVX2 SiLU approximation, including the order of its
// rounded operations. The GPU-only layers use a different approximation.
static __device__ float host_exp(float x) {
    float z=__fmaf_rn(x,0x1.715476p0f,0x1.8p23f);
    float n=z-0x1.8p23f;
    float r=__fmaf_rn(-n,0x1.7f7d1cp-20f,__fmaf_rn(-n,0x1.62e4p-1f,x));
    float r2=__fmul_rn(r,r);
    float hi=__fmaf_rn(0x1.0e4020p-7f,r,0x1.573e2ep-5f);
    float lo=__fmaf_rn(0x1.555e66p-3f,r,0x1.fffdb6p-2f);
    float p=__fmaf_rn(__fmaf_rn(hi,r2,lo),r2,__fmul_rn(0x1.ffffecp-1f,r));
    unsigned e=__float_as_uint(z)<<23;
    if (fabsf(n)<=126) {
        float k=__uint_as_float(e+0x3f800000u);
        return __fmaf_rn(p,k,k);
    }
    if (fabsf(n)>192) return n>0?CUDART_INF_F:0.0f;
    unsigned adjust=n>0?0:0x82000000u;
    float small=__uint_as_float(e-adjust);
    return __fmul_rn(__fmaf_rn(p,small,small),__uint_as_float(0x7f000000u+adjust));
}

// One CTA owns one Q8_K block. Prefer the first maximum in input
// order, including equal-magnitude opposite signs in different warps.
static __device__ unsigned long long largest(unsigned long long v) {
    for (int s=16;s;s/=2) {
        auto other=__shfl_xor_sync(0xffffffff,v,s);
        if (other>v) v=other;
    }
    return v;
}

static __global__ void whole_pack(const float *pairs,const SplitBatch *batch,
                                  DownJob *jobs,float *inspect) {
    int j=blockIdx.y,b=blockIdx.x,t=threadIdx.x,i=b*256+t;
    auto *gate=pairs+j*1536;
    float g=gate[i];
    float y=__fmul_rn(__fdiv_rn(g,__fadd_rn(1.f,host_exp(0.f-g))),gate[i+768]);
    if (inspect) inspect[768*j+i]=y;
    auto &job=jobs[j];
    if (!t && !b) job.slot=batch->jobs[16+j].slot;
    auto &dst=reinterpret_cast<Input *>(job.input)[b];
    __shared__ unsigned long long peaks[8];
    __shared__ float scale;
    unsigned bits=__float_as_uint(y);
    auto key=(static_cast<unsigned long long>(bits&0x7fffffffu)<<32) |
             ((255-t)<<1) | (bits>>31);
    key=largest(key);
    if (!(t%32)) peaks[t/32]=key;
    __syncthreads();
    if (t<32) {
        key=largest(t<8?peaks[t]:0);
        if (!t) {
            float peak=__uint_as_float(unsigned(key>>32)|(unsigned(key)<<31));
            scale=peak?__fdiv_rn(-127.f,peak):0;
            dst.d=peak?__fdiv_rn(1.f,scale):0;
        }
    }
    __syncthreads();
    int q=__float2int_rn(__fmul_rn(scale,y));
    reinterpret_cast<signed char *>(dst.q)[t]=q;
    for (int s=8;s;s/=2) q+=__shfl_xor_sync(0xffffffff,q,s,16);
    if (!(t%16)) dst.sums[t/16]=q;
}
