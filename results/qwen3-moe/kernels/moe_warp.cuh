#pragma once

// Decode four scales in parallel, one byte per dp4a. The low nibbles
// live in alternating bytes; each high byte supplies two two-bit fields.
template<bool packed>
__device__ float stripe_dot(const Q3 &w,int col,const int *x,const float *d) {
    int part=(col/4)%2,half=col/8;
    unsigned bits=pair(w.bits,col);
    unsigned pos=pair(w.sign,col%8)>>(4*half);
    unsigned scales=0;
    if constexpr (packed) {
        auto *p=reinterpret_cast<const unsigned short *>(w.scales);
        unsigned lo=__byte_perm(pair(p,0),pair(p,1),part?0x7531:0x6420);
        unsigned hi=pair(p,2);
        hi=__byte_perm(hi,hi>>2,part?0x7531:0x6420);
        scales=(((lo>>(4*half))&0x0f0f0f0fu)|(((hi>>(4*half))&0x03030303u)<<4));
    }
    float sum=0;
    #pragma unroll
    for (int k=0;k<4;k++) {
        int s;
        if constexpr (packed) s=int((scales>>(8*k))&63)-32;
        else {
            int lo=(w.scales[part+2*k]>>(4*half))&15;
            int hi=(w.scales[8+part+2*(k%2)]>>(4*half+2*(k/2)))&3;
            s=lo+16*hi-32;
        }
        unsigned u=((bits>>(2*k))&0x03030303u)|(((pos>>k)&0x01010101u)<<2);
        int q=int((u+0x7c7c7c7cu)^0x80808080u);
        sum=__fmaf_rn(d[k],float(__dp4a(q,x[k],0)*s),sum);
    }
    return __fmul_rn(__half2float(w.d),sum);
}

template<int rows,int unroll,bool packed>
__global__ void striped_gate(const Q3 *__restrict__ up,const Q3 *__restrict__ gate,
                             const Q8 *__restrict__ input,const int *__restrict__ ids,float *dst) {
    int lane=threadIdx.x%32,slot=blockIdx.y;
    int row=blockIdx.x*rows+threadIdx.x/32,base=(ids[slot]*768+row)*8;
    __shared__ int words[4][128];
    __shared__ float scale[4][128];
    if (threadIdx.x<128) {
        int j=threadIdx.x;
        #pragma unroll
        for (int k=0;k<4;k++) {
            auto &x=input[4*(j/8)+k];
            words[k][j]=x.q[j%8];
            scale[k][j]=__half2float(x.d);
        }
    }
    __syncthreads();
    float u=0,g=0;
    #pragma unroll unroll
    for (int j=0;j<4;j++) {
        int b=base+2*j+lane/16;
        int x[4];
        float d[4];
        #pragma unroll
        for (int k=0;k<4;k++) {
            x[k]=words[k][32*j+lane];
            d[k]=scale[k][32*j+lane];
        }
        u=__fadd_rn(u,stripe_dot<packed>(up[b],lane%16,x,d));
        g=__fadd_rn(g,stripe_dot<packed>(gate[b],lane%16,x,d));
    }
    for (int mask=16;mask;mask/=2) {
        u+=__shfl_xor_sync(0xffffffff,u,mask);
        g+=__shfl_xor_sync(0xffffffff,g,mask);
    }
    if (!lane) dst[slot*768+row]=u*(g/(1.0f+expf(-g)));
}

template<int rows>
__global__ void staged_down(const Q4 *__restrict__ data,const Q8 *__restrict__ input,
                            const int *__restrict__ ids,float *dst) {
    int slot=blockIdx.y,lane=threadIdx.x%16,row=blockIdx.x*rows+threadIdx.x/16;
    __shared__ Staged4 buf;
    if (threadIdx.x<48) buf.load(input+32*slot,threadIdx.x);
    __syncthreads();
    auto w=data+(ids[slot]*2048+row)*3;
    float v=__fadd_rn(buf.dot(w[0],lane),buf.dot(w[2],lane+32));
    v=__fadd_rn(v,buf.dot(w[1],lane+16));
    for (int shift=8;shift;shift/=2) v+=__shfl_xor_sync(0xffffffff,v,shift,16);
    if (!lane) dst[slot*2048+row]=v;
}
