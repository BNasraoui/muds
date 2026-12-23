// Compress the proposal model only. One scale per original Q8 block;
// represent a 4-bit signed weight shifted left 4 so DP4A consumes it
// without a separate bytewise sign extension.
struct DraftQ {
    float scale[96];
    int words[8*96];
};
__device__ __forceinline__ float half_value(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0,%1;":"=f"(f):"h"(h));
    return f;
}
extern "C" __global__ void shrink(const unsigned short *scale,const unsigned *in,
                                 unsigned short *d,unsigned *out,int plane) {
    int i=blockIdx.x*128+threadIdx.x;
    unsigned words[8];
    int peak=0;
    #pragma unroll
    for (int j=0;j<8;j++) {
        words[j]=in[i+j*plane];
        #pragma unroll
        for (int k=0;k<4;k++) {
            int x=(signed char)(words[j]>>(8*k));
            if (abs(x)>abs(peak)) peak=x;
        }
    }
    float factor=-float(peak)/8;
    float inv=peak ? 1.f/factor:0.f;
    unsigned packed[4]={};
    #pragma unroll
    for (int j=0;j<8;j++) {
        #pragma unroll
        for (int k=0;k<4;k++) {
            int v=(signed char)(words[j]>>(8*k));
            int q=min(7,max(-8,__float2int_rn(v*inv)));
            packed[j%4]|=unsigned(q&15)<<(8*k+4*(j/4));
        }
    }
    reinterpret_cast<uint4 *>(out)[i]=make_uint4(packed[0],packed[1],packed[2],packed[3]);
    float s=half_value(scale[i])*factor/16.f;
    unsigned short h;
    asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(s));
    d[i]=h;
}

template<int T,int Blocks>
__device__ __forceinline__ void draft4(const unsigned short *__restrict__ d,
        const uint4 *__restrict__ w,const DraftQ *__restrict__ x,float *__restrict__ y,int rows) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    float acc[T]={};
    #pragma unroll
    for (int b=0;b<Blocks;b+=32) {
        int i=row*Blocks+b+lane;
        uint4 packed=w[i];
        unsigned v[4]={packed.x,packed.y,packed.z,packed.w};
        float scale=half_value(d[i]);
        #pragma unroll
        for (int t=0;t<T;t++) {
            int sum=0;
            #pragma unroll
            for (int j=0;j<8;j++) {
                unsigned q=(v[j%4]<<(j<4 ? 4 : 0))&0xf0f0f0f0u;
                asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(sum):"r"(q),"r"(x[t].words[b+lane+96*j]),"r"(sum));
            }
            acc[t]=fmaf(float(sum),scale*x[t].scale[b+lane],acc[t]);
        }
    }
    #pragma unroll
    for (int t=0;t<T;t++) {
        float v=acc[t];
        #pragma unroll
        for (int s=16;s;s>>=1) v+=__shfl_xor_sync(0xffffffff,v,s);
        if (!lane) y[t*rows+row]=v;
    }
}
#define DRAFT(T,B) \
extern "C" __global__ void draft_##T##_##B(const unsigned short *d,const uint4 *w, \
        const DraftQ *x,float *y,int rows) { draft4<T,B>(d,w,x,y,rows); }
DRAFT(1,32)
DRAFT(2,32)
DRAFT(1,64)
DRAFT(2,64)
DRAFT(1,96)
DRAFT(2,96)
