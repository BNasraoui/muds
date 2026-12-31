#define FLASH_DRAFT
#define Q5 1
#define HIDDEN 4096
#define FF 12288
#define HEADS 32
#include "attention.cu"

struct Feature {
    float scale[640];
    int words[8][640];
};

// Concatenate the five post-residual states at a given token position.
extern "C" __global__ void features(const float *data,Feature *dst,int start) {
    int t=blockIdx.y,j=blockIdx.x*256+threadIdx.x,b=j/32,lane=j%32;
    float v=data[(j/4096*cache_positions+start+t)*4096+j%4096];
    float peak=warp_reduce<true>(fabsf(v));
    if (!lane) dst[t].scale[b]=peak/127.f;
    unsigned word=__float2int_rn(v*(peak?127.f/peak:0.f))&255;
    word|=__shfl_down_sync(0xffffffff,word,1)<<8;
    word|=__shfl_down_sync(0xffffffff,word,2)<<16;
    if (!(lane&3)) dst[t].words[lane/4][b]=word;
}

template<int T,bool FeatureInput,bool Compact=false>
__device__ __forceinline__ void mat(const unsigned short *__restrict__ scales,
        const int4 *__restrict__ w,const void *__restrict__ source,float *__restrict__ y,
        int blocks,int plane,int pitch,int n) {
    constexpr int R=4;
    int row=(blockIdx.y*blockDim.x+threadIdx.x)/32*R,lane=threadIdx.x%32;
    int first=blockIdx.x*T;
    float acc[T][R]={};
    #pragma unroll 1
    for (int b=lane;b<blocks;b+=32) {
        int4 a[R],c[R];
        float s[R];
        #pragma unroll
        for (int r=0;r<R;r++) {
            int i=(row+r)*blocks+b;
            int4 v=w[i];
            if (Compact) {
                #define LOW(x) int((unsigned(x)<<4)&0xf0f0f0f0u)
                #define HIGH(x) int(unsigned(x)&0xf0f0f0f0u)
                a[r]=make_int4(LOW(v.x),LOW(v.y),LOW(v.z),LOW(v.w));
                c[r]=make_int4(HIGH(v.x),HIGH(v.y),HIGH(v.z),HIGH(v.w));
                #undef LOW
                #undef HIGH
            } else {
                a[r]=v;
                c[r]=w[i+plane];
            }
            s[r]=from_half(scales[i]);
        }
        #pragma unroll
        for (int t=0;t<T;t++) {
            int x[8];
            float scale;
            if (FeatureInput) {
                auto &p=static_cast<const Feature *>(source)[first+t];
                scale=p.scale[b];
                #pragma unroll
                for (int j=0;j<8;j++) x[j]=p.words[j][b];
            } else {
                auto &p=static_cast<const Quant *>(source)[first+t];
                scale=p.scale[b];
                #pragma unroll
                for (int j=0;j<8;j++) x[j]=p.words[j*stride+b];
            }
            #pragma unroll
            for (int r=0;r<R;r++) {
                int z=0;
                #define DOT(v,i) asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(z):"r"(v),"r"(x[i]),"r"(z))
                DOT(a[r].x,0); DOT(a[r].y,1); DOT(a[r].z,2); DOT(a[r].w,3);
                DOT(c[r].x,4); DOT(c[r].y,5); DOT(c[r].z,6); DOT(c[r].w,7);
                #undef DOT
                acc[t][r]=fmaf(float(z),s[r]*scale,acc[t][r]);
            }
        }
    }
    #pragma unroll
    for (int t=0;t<T;t++) {
        #pragma unroll
        for (int r=0;r<R;r++) {
            float v=warp_reduce(acc[t][r]);
            if (!lane && first+t<n) y[(first+t)*pitch+row+r]=v;
        }
    }
}

#define MM(T,F) \
extern "C" __global__ void mat_##T##_##F(const unsigned short *s,const int4 *w,const void *x, \
        float *y,int blocks,int plane,int pitch,int n) { mat<T,F>(s,w,x,y,blocks,plane,pitch,n); }
MM(2,0)
MM(4,0)
MM(8,0)
MM(16,0)
MM(2,1)
MM(4,1)
MM(8,1)
MM(16,1)
extern "C" __global__ void compact(const unsigned short *s,const int4 *w,const void *x,
        float *y,int blocks,int plane,int pitch,int n) {
    mat<16,false,true>(s,w,x,y,blocks,plane,pitch,n);
}

// Estimate draft confidence. The 8B verifier still scores all 151936
// rows even when a proposal is cut short by a small margin.
extern "C" __global__ void draft_select(const float *scores,int *state,int rows) {
    int j=threadIdx.x;
    scores+=blockIdx.x*rows;
    Choice x={-3.4028234e38f,0};
    Choice runner={-3.4028234e38f,0};
    for (int i=j;i<rows;i+=256) {
        float v=scores[i];
        Choice next=best(x,{v,i});
        runner=best(runner,next.id==i?x:Choice{v,i});
        x=next;
    }
    Choice first=block_best(x);
    __shared__ Choice top;
    if (!j) top=first;
    __syncthreads();
    Choice second=block_best(top.id==x.id ? runner:x);
    if (!j) {
        state[blockIdx.x]=top.id;
        state[blockIdx.x+16]=__float_as_int(top.value-second.value);
        state[blockIdx.x+32]=second.id;
    }
}

// Draft only. Keep the two Q6 half-group multipliers. The high nibbles
// represent 16*q, while q is rounded from the 6-bit code divided by 4.
extern "C" __global__ void draft_head4(const unsigned *src,uint4 *dst) {
    constexpr int plane=151936*128;
    int i=blockIdx.x*128+threadIdx.x;
    unsigned word[4]={};
    #pragma unroll
    for (int j=0;j<4;j++) {
        unsigned raw=src[i+j*plane];
        #pragma unroll
        for (int k=0;k<2;k++) {
            unsigned z=src[i+(4+k)*plane]>>(2*j);
            #pragma unroll
            for (int l=0;l<4;l++) {
                int q=((raw>>(l*8+4*k))&15)|(((z>>(l*8))&3)<<4);
                q=q>=32?q-64:q;
                int v=min(7,__float2int_rn(q*0.25f));
                word[j]|=unsigned(v&15)<<(l*8+4*k);
            }
        }
    }
    dst[i]=make_uint4(word[0],word[1],word[2],word[3]);
}

// The only approximate head is the proposer's. Dynamically supply rows
// for prompt tokens (e.g., identifiers) outside the dense vocabulary prefix.
template<int T,bool Tiny=false>
__device__ __forceinline__ void shortlist_head(const unsigned *d,const unsigned *w,
        const Quant *x,float *y,const int *map,int count,int n) {
    constexpr int plane=151936*128;
    int lane=threadIdx.x%32,idx=(blockIdx.x*blockDim.x+threadIdx.x)/32*4;
    int first=blockIdx.y*T;
    float acc[T][4]={};
    #pragma unroll 1
    for (int b=lane;b<128;b+=32) {
        #pragma unroll
        for (int r=0;r<4;r++) {
            int i=map[idx+r]*128+b;
            unsigned meta=d[i];
            float base=from_half(meta&65535);
            uint4 pack;
            if (Tiny) {
                pack=reinterpret_cast<const uint4 *>(w)[i];
                base*=0.25f;
            }
            #pragma unroll
            for (int k=0;k<2;k++) {
                float s=base*(signed char)(meta>>(16+8*k));
                unsigned z=Tiny?0:w[i+(4+k)*plane];
                int a[4];
                #pragma unroll
                for (int j=0;j<4;j++) {
                    if (Tiny) {
                        unsigned v[]={pack.x,pack.y,pack.z,pack.w};
                        a[j]=(v[j]<<(4-4*k))&0xf0f0f0f0u;
                    } else {
                        unsigned lo=(w[i+j*plane]>>(4*k))&0x0f0f0f0fu;
                        unsigned hi=(z>>(2*j))&0x03030303u;
                        a[j]=lo|(hi<<4)|((hi&0x02020202u)*0x60u);
                    }
                }
                #pragma unroll
                for (int t=0;t<T;t++) {
                    int dot=0;
                    #pragma unroll
                    for (int j=0;j<4;j++)
                        asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(dot):
                            "r"(a[j]),"r"(x[first+t].words[b+(k*4+j)*stride]),"r"(dot));
                    acc[t][r]=fmaf(float(dot),s*x[first+t].scale[b],acc[t][r]);
                }
            }
        }
    }
    #pragma unroll
    for (int t=0;t<T;t++) {
        #pragma unroll
        for (int r=0;r<4;r++) {
            float v=warp_reduce(acc[t][r]);
            if (!lane && first+t<n) y[(first+t)*count+idx+r]=v;
        }
    }
}
extern "C" __global__ void propose_head(const unsigned *d,const unsigned *w,const Quant *x,
                                       float *y,const int *map,int count,int n) {
    shortlist_head<8>(d,w,x,y,map,count,n);
}
extern "C" __global__ __launch_bounds__(128,3) void propose_small(const unsigned *d,
        const unsigned *w,const Quant *x,float *y,const int *map,int count,int n) {
    shortlist_head<8,true>(d,w,x,y,map,count,n);
}
