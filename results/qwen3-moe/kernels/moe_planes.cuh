#pragma once

// Reorder the already padded hybrid cache. A group of 16 rows supplies
// all 128 threads with one contiguous plane of signs and two of low bits.
struct Plane {
    unsigned high[128],low[2][128];
    uint4 header[16];
};
static_assert(sizeof(Plane)==16*sizeof(Weight));

static __device__ void plane_row(Plane *dst,const Weight *src) {
    int t=threadIdx.x,row=t/8,lane=t%8;
    for (int b=0;b<8;b++) {
        const auto &w=src[row*8+b];
        auto &p=dst[b];
        p.high[t]=w.high[lane];
        p.low[0][t]=w.low[lane];
        p.low[1][t]=w.low[lane+8];
        if (!lane) {
            // Two interleaved sets of eight six-bit scales. Store
            // low nibbles together and both upper bitplanes in z.
            unsigned lo[2]{},hi=0;
            for (int j=0;j<16;j++) {
                unsigned l=(w.scale[j%8]>>(4*(j/8)))&15;
                unsigned h=(w.scale[8+j%4]>>(2*(j/4)))&3;
                lo[j%2]|=l<<(4*(j/2));
                hi|=h<<(16*(j%2)+2*(j/2));
            }
            p.header[row]=make_uint4(lo[0],lo[1],hi,__half_as_ushort(w.d));
        }
    }
}

#ifdef MICRO_PLANES
// Upload one ordinary padded tile and turn it into planes in place.
// Stage the entire tile before the first write, even across warp boundaries.
static __global__ void install_planes(Weight *slots) {
    int tile=blockIdx.y*48+blockIdx.x;
    auto *src=slots+tile*128;
    __shared__ Weight staged[128];
    staged[threadIdx.x]=src[threadIdx.x];
    __syncthreads();
    plane_row(reinterpret_cast<Plane *>(src),staged);
}
#else
static __global__ void transpose_planes(const Weight *src,Plane *dst) {
    int tile=blockIdx.y*48+blockIdx.x;
    plane_row(dst+tile*8,src+tile*128);
}
#endif

template<int unroll,bool stage>
static __global__ void plane_project(const Plane *weights,const SplitBatch *batch,float *out) {
    int job=blockIdx.y,t=threadIdx.x,lane=t%8;
    auto pick=batch->jobs[job];
    auto *p=weights+(pick.slot*48+blockIdx.x)*8;
    auto *x=reinterpret_cast<const Input *>(batch->input[pick.token]);
    __shared__ int words[512];
    if constexpr (stage) {
        for (int i=t;i<512;i+=128) words[i]=x[i/64].q[i%64];
        __syncthreads();
    }
    float acc=0;
    #pragma unroll unroll
    for (int b=0;b<8;b++) {
        auto meta=p[b].header[t/8];
        unsigned high=~p[b].high[t];
        unsigned low[]={p[b].low[0][t],p[b].low[1][t]};
        unsigned minor=lane<4?meta.x:meta.y;
        unsigned major=meta.z>>(lane<4?0:16);
        int dot=0;
        #pragma unroll
        for (int j=0;j<8;j++) {
            int scale=int(((minor>>(4*j))&15)|(((major>>(2*j))&3)<<4))-32;
            unsigned bits=(low[j/4]>>(2*(j%4)))&0x03030303u;
            int q=int(bits|(((high>>j)&0x01010101u)*252u));
            int a=stage?words[b*64+8*j+lane]:x[b].q[8*j+lane];
            dot+=scale*__dp4a(q,a,0);
        }
        float d=__half2float(__ushort_as_half(meta.w));
        acc=__fmaf_rn(__fmul_rn(d,x[b].d),float(dot),acc);
    }
    for (int k=4;k;k>>=1) acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,k,8));
    if (!lane) out[job*768+blockIdx.x*16+t/8]=acc;
}
