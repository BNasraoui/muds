#pragma once

// One slot per partial dot, laid out in the order lanes will consume it.
struct Staged4 {
    int a[2][256],b[2][256],ones[2][256];
    float d[2][256];
    __device__ void load(const Q8 *x,int j) {
        #pragma unroll
        for (int i=0;i<2;i++) {
            auto &v=x[2*(j/4)+i];
            int u=v.q[j%4],z=v.q[4+j%4];
            a[i][j]=u;
            b[i][j]=z;
            ones[i][j]=__dp4a(0x01010101,u,__dp4a(0x01010101,z,0));
            d[i][j]=__half2float(v.d);
        }
    }
    __device__ float dot(const Q4 &w,int j) const {
        int group=j%16/4,col=j%4;
        unsigned lo=w.bits[8*group+col],hi=w.bits[8*group+col+4];
        unsigned s=w.scales[group%2],m=w.scales[group%2+2],extra=w.scales[group%2+4];
        if (group>=2) {
            s=((s&0xc0c0)>>2)|(extra&0x0f0f);
            m=((m&0xc0c0)>>2)|((extra>>4)&0x0f0f);
        }
        float sum=0,bias=0;
        #pragma unroll
        for (int i=0;i<2;i++) {
            int z=__dp4a(int((lo>>(4*i))&0x0f0f0f0f),a[i][j],0);
            z=__dp4a(int((hi>>(4*i))&0x0f0f0f0f),b[i][j],z);
            sum=__fmaf_rn(float(z*int((s>>(8*i))&63)),d[i][j],sum);
            bias=__fmaf_rn(float(ones[i][j]*int((m>>(8*i))&63)),d[i][j],bias);
        }
        return __half2float(w.d)*sum-__half2float(w.m)*bias;
    }
};

struct Staged6 {
    int x[2][256];
    float d[2][256];
    __device__ void load(const Q8 *input,int j) {
        #pragma unroll
        for (int i=0;i<2;i++) {
            auto &v=input[4*(j/16)+j%16/8+2*i];
            x[i][j]=v.q[j%8];
            d[i][j]=__half2float(v.d);
        }
    }
    __device__ float dot(const Q6 &w,int j,float acc) const {
        int lane=j%32,half=lane/16,group=lane%16/8;
        unsigned lo=pair(w.low,lane),hi=pair(w.high,8*half+lane%8)>>(2*group);
        float v=0;
        #pragma unroll
        for (int i=0;i<2;i++) {
            unsigned u=((lo>>(4*i))&0x0f0f0f0fu)|(((hi>>(4*i))&0x03030303u)<<4);
            int q=int((u+0x60606060u)^0x80808080u);
            int s=w.scales[8*half+lane%16/4+4*i];
            v=__fmaf_rn(d[i][j],float(s*__dp4a(q,x[i][j],0)),v);
        }
        return __fmaf_rn(__half2float(w.d),v,acc);
    }
};

template<int blocks,int rows,int unroll,class W>
__global__ void staged_dense(const W *__restrict__ data,const Q8 *__restrict__ x,const float *bias,float *dst) {
    constexpr bool six=sizeof(W)==210;
    using Buffer=typename std::conditional<six,Staged6,Staged4>::type;
    __shared__ Buffer buf;
    for (int j=threadIdx.x;j<blocks*(six?32:16);j+=rows*32) buf.load(x,j);
    __syncthreads();
    int row=blockIdx.x*rows+threadIdx.x/32,lane=threadIdx.x%32;
    auto w=data+row*blocks;
    float sum=0;
    #pragma unroll unroll
    for (int j=0;j<4;j++) {
        int p=32*j+lane;
        float v;
        if constexpr (six) {
            v=buf.dot(w[j],p,0);
            v=buf.dot(w[j+4],p+128,v);
        } else {
            v=buf.dot(w[p/16],p);
            if constexpr (blocks==16) v=__fadd_rn(v,buf.dot(w[p/16+8],p+128));
        }
        sum=__fadd_rn(sum,v);
    }
    for (int shift=16;shift;shift/=2) sum+=__shfl_xor_sync(0xffffffff,sum,shift);
    if (!lane) dst[row]=bias?sum+bias[row]:sum;
}
