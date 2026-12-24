#pragma once

struct Staged3 {
    int words[4][128];
    float scales[4][128];
    __device__ void load(const Q8 *x,int j) {
        #pragma unroll
        for (int i=0;i<4;i++) {
            auto &v=x[4*(j/8)+i];
            words[i][j]=v.q[j%8];
            scales[i][j]=__half2float(v.d);
        }
    }
    __device__ float dot(const Q3 &w,int j) const {
        int x[4];
        float d[4];
        #pragma unroll
        for (int i=0;i<4;i++) {
            x[i]=words[i][j];
            d[i]=scales[i][j];
        }
        return product(w,j%16,x,d);
    }
};

// Independent accumulators keep the original four partials in order.
// Read the same weight for four positions before moving to the next block.
template<int blocks,class W>
__global__ void multi_dense(const W *__restrict__ data,const Q8 *__restrict__ input,float *dst) {
    constexpr bool six=sizeof(W)==210,three=sizeof(W)==110;
    using Buffer=std::conditional_t<three,Staged3,std::conditional_t<six,Staged6,Staged4>>;
    constexpr int items=blocks*(six?32:16);
    __shared__ Buffer buf[4];
    int first=4*blockIdx.y;
    for (int i=threadIdx.x;i<4*items;i+=256)
        buf[i/items].load(input+(first+i/items)*8*blocks,i%items);
    __syncthreads();
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    auto w=data+row*blocks;
    float sum[4]{};
    #pragma unroll 1
    for (int j=0;j<4;j++) {
        int p=32*j+lane;
        #pragma unroll
        for (int t=0;t<4;t++) {
            float v;
            if constexpr (six) {
                v=buf[t].dot(w[j],p,0);
                v=buf[t].dot(w[j+4],p+128,v);
            } else {
                v=buf[t].dot(w[p/16],p);
                if constexpr (blocks==16) v=__fadd_rn(v,buf[t].dot(w[p/16+8],p+128));
            }
            sum[t]=__fadd_rn(sum[t],v);
        }
    }
    #pragma unroll
    for (int t=0;t<4;t++) {
        for (int s=16;s;s/=2) sum[t]+=__shfl_xor_sync(0xffffffff,sum[t],s);
        if (!lane) dst[(first+t)*gridDim.x*8+row]=sum[t];
    }
}
