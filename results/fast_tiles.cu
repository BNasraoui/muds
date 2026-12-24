#define HIDDEN 4096
#define HEADS 32
#define FF 12288
#define Q5 1
#include <type_traits>
#include "../gpu/kernels.cu"
#include "context.hpp"

// Move each block's eight input words into two aligned vector loads.
struct Packed {
    int4 lo[stride],hi[stride];
    float scale[stride];
    int sum[stride];
};
struct FeaturePanel {
    int4 lo[640],hi[640];
    float scale[640];
};
extern "C" __global__ void repack(const Quant *src,Packed *dst,int blocks) {
    int b=128*blockIdx.x+threadIdx.x;
    auto &q=src[blockIdx.y];
    auto &p=dst[blockIdx.y];
    p.lo[b]=make_int4(q.words[b],q.words[b+stride],q.words[b+2*stride],q.words[b+3*stride]);
    p.hi[b]=make_int4(q.words[b+4*stride],q.words[b+5*stride],q.words[b+6*stride],q.words[b+7*stride]);
    p.scale[b]=q.scale[b];
    p.sum[b]=q.sum[b];
}

// One vector fetch plus a sign word per group. The sign word is
// complemented once at upload so offset dots need no sign extension.
extern "C" __global__ void group_bank(const unsigned *w,unsigned *out,int plane) {
    int i=blockIdx.x*128+threadIdx.x;
    reinterpret_cast<uint4 *>(out)[i]=make_uint4(w[i],w[i+plane],w[i+2*plane],w[i+3*plane]);
    out[4*plane+i]=~w[4*plane+i];
}

struct Slab {
    int4 lo[32],hi[32];
    float scale[32];
};
template<int Layout>
__device__ __forceinline__ int slab_index(int t,int b,int blocks) {
    if (Layout==1) return t*(blocks/32)+b/32;
    if (Layout==2) return (b/32)*64+t;
    if (Layout==3) return (t/16*(blocks/32)+b/32)*16+t%16;
    return (t/8*(blocks/32)+b/32)*8+t%8;
}

template<int Half,int L,int R>
__device__ __forceinline__ void fold_tokens(float (*acc)[R]) {
    #pragma unroll
    for (int t=0;t<Half;t++) {
        #pragma unroll
        for (int r=0;r<R;r++)
            acc[t][r]+=__shfl_xor_sync(0xffffffff,acc[t+Half][r],Half*L);
    }
    if constexpr (Half>1) fold_tokens<Half/2,L,R>(acc);
}

template<int R,int T,bool Vec,bool Offset,bool Swap,bool Group=false,int Fixed=0,int Strip=1,
         bool Permute=false,int Unroll=1,int Layout=0,int Part=0,bool Biased=false,bool Scatter=false,
         bool Five=false,int Bits=5,int Stage=0,int StageMode=0>
__device__ __forceinline__ void fast_tile(const unsigned short *__restrict__ d,
        const unsigned *__restrict__ w,const void *__restrict__ input,float *__restrict__ y,
        int blocks,int rows,int pitch,int n) {
    if (Fixed) blocks=Fixed;
    int block=blockIdx.y*Strip+blockIdx.x%Strip;
    int row=(block*blockDim.x+threadIdx.x)/32*R;
    int lane=threadIdx.x%32,first=blockIdx.x/Strip*T,plane=rows*blocks;
    float acc[T][R]={};
    __shared__ Slab panel[Stage?T:1];
    __shared__ int4 low[T][32],high[T][32];
    __shared__ float gain[T][32];
    #pragma unroll Unroll
    for (int b=lane;b<blocks;b+=32) {
        if constexpr (Stage) {
            __syncthreads();
            #pragma unroll
            for (int i=0;i<T;i+=Stage) {
                int t=threadIdx.x/32+i;
                using Panel=typename std::conditional<Fixed==640,FeaturePanel,Packed>::type;
                auto &p=static_cast<const Panel *>(input)[first+t];
                if constexpr (!StageMode) {
                    panel[t].lo[lane]=p.lo[b];
                    panel[t].hi[lane]=p.hi[b];
                    panel[t].scale[lane]=p.scale[b];
                } else {
                    if constexpr (StageMode<3) low[t][lane]=p.lo[b];
                    if constexpr (StageMode==1) high[t][lane]=p.hi[b];
                    if constexpr (StageMode>1) gain[t][lane]=p.scale[b];
                }
            }
        }
        int a[R][8];
        float scale[R];
        #pragma unroll
        for (int r=0;r<R;r++) {
            int i=(row+r)*blocks+b;
            scale[r]=from_half(d[i]);
            unsigned sign=Bits==5?w[i+4*plane]:0;
            unsigned v[4];
            if (Group) {
                uint4 a=reinterpret_cast<const uint4 *>(w)[i];
                v[0]=a.x;v[1]=a.y;v[2]=a.z;v[3]=a.w;
                sign=~sign;
            }
            if constexpr (Bits==4 || Bits==8) {
                auto *pairs=reinterpret_cast<const int4 *>(w);
                int4 lo=pairs[i],hi=Bits==4?lo:pairs[i+plane];
                int words[]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
                #pragma unroll
                for (int j=0;j<8;j++)
                    a[r][j]=Bits==4?(unsigned(words[j])<<(j<4?4:0))&0xf0f0f0f0u:words[j];
            } else if constexpr (Five) {
                if (!Group) {
                    #pragma unroll
                    for (int j=0;j<4;j++) v[j]=w[i+j*plane];
                }
                unsigned last=Group?~sign:sign;
                #pragma unroll
                for (int j=0;j<4;j++) a[r][j]=v[j]&0xf8f8f8f8u;
                a[r][4]=last&0xf8f8f8f8u;
                a[r][5]=((v[0]<<5)&0xe0e0e0e0u)|((v[1]<<3)&0x18181818u);
                a[r][6]=((v[2]<<5)&0xe0e0e0e0u)|((v[3]<<3)&0x18181818u);
                a[r][7]=((last<<5)&0xe0e0e0e0u)|((v[1]<<1)&0x08080808u)|((v[3]<<2)&0x10101010u);
            } else {
                #pragma unroll
                for (int j=0;j<8;j++) {
                    unsigned pair=Group?v[j%4]:w[i+j%4*plane];
                    unsigned lo=(pair>>(j/4*4))&0x0f0f0f0fu;
                    if (Permute) {
                        unsigned ext;
                        asm("prmt.b32 %0,%1,0,0xba98;":"=r"(ext):"r"(sign<<(7-j)));
                        asm("lop3.b32 %0,%1,%2,0x0f0f0f0f,0xe4;":"=r"(a[r][j]):
                            "r"(pair>>(j/4*4)),"r"(ext));
                    } else if (Offset) {
                        unsigned hi=j<=4 ? sign<<(4-j) : sign>>(j-4);
                        a[r][j]=lo|((~hi)&0x10101010u);
                    } else {
                        a[r][j]=lo|(((sign>>j)&0x01010101u)*0xf0u);
                    }
                }
            }
        }
        if constexpr (Stage) __syncthreads();
        #pragma unroll
        for (int t=0;t<T;t++) {
            auto &q=static_cast<const Quant *>(input)[first+t];
            auto &p=static_cast<const Packed *>(input)[first+t];
            int x[8],init=0;
            float factor;
            if constexpr (StageMode) {
                int4 lo=StageMode<3?low[t][lane]:p.lo[b],hi=StageMode==1?high[t][lane]:p.hi[b];
                x[0]=lo.x; x[1]=lo.y; x[2]=lo.z; x[3]=lo.w;
                x[4]=hi.x; x[5]=hi.y; x[6]=hi.z; x[7]=hi.w;
                factor=StageMode>1?gain[t][lane]:p.scale[b];
            } else if (Layout || Stage) {
                auto &s=Stage?panel[t]:static_cast<const Slab *>(input)[slab_index<Layout>(first+t,b,blocks)];
                int4 lo=s.lo[lane],hi=s.hi[lane];
                x[0]=lo.x; x[1]=lo.y; x[2]=lo.z; x[3]=lo.w;
                x[4]=hi.x; x[5]=hi.y; x[6]=hi.z; x[7]=hi.w;
                factor=s.scale[lane];
            } else if (Vec) {
                int4 lo=p.lo[b],hi=p.hi[b];
                x[0]=lo.x; x[1]=lo.y; x[2]=lo.z; x[3]=lo.w;
                x[4]=hi.x; x[5]=hi.y; x[6]=hi.z; x[7]=hi.w;
                factor=p.scale[b];
            } else {
                #pragma unroll
                for (int j=0;j<8;j++) x[j]=q.words[b+j*stride];
                factor=q.scale[b];
            }
            if (Offset) init=-16*(Vec?p.sum[b]:q.sum[b]);
            #pragma unroll
            for (int r=0;r<R;r++) {
                int dot=init+(Biased?0x4b400000:0);
                #pragma unroll
                for (int j=0;j<8;j++)
                    asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(dot):"r"(a[r][j]),"r"(x[j]),"r"(dot));
                // |dot| <= 32*16*127. Throughout this interval the
                // biased bit pattern has FP32 ULP=1; subtraction is exact.
                float value=Biased?__int_as_float(dot)-12582912.f:float(dot);
                acc[t][r]=fmaf(value,scale[r]*factor,acc[t][r]);
            }
        }
    }
    if constexpr (Scatter) {
        // The activation at register t belongs to token t XOR (lane / L).
        // At each stage the other lane's upper registers align with our
        // lower registers. Discard a half after each original addition.
        constexpr int L=32/T;
        fold_tokens<T/2,L,R>(acc);
        int token=first+lane/L;
        #pragma unroll
        for (int r=0;r<R;r++) {
            float v=acc[0][r];
            #pragma unroll
            for (int s=L/2;s;s/=2) v+=__shfl_xor_sync(0xffffffff,v,s);
            if (lane%L==0 && token<n) y[token*pitch+row+r]=v;
        }
    } else if constexpr (Part>0) {
        static_assert(R==4 && T%Part==0);
        // Transpose only within the warp. Each of the 32 readers owns
        // one (token,row,lane subset). The shared permutation assigns
        // distinct banks without altering the ordered FP32 reduction.
        constexpr int L=8/Part;
        __shared__ float4 scratch[4][Part][32];
        auto &cache=scratch[threadIdx.x/32];
        int token=lane/4%Part,r=lane%4,sub=lane/(Part*4);
        #pragma unroll
        for (int t=0;t<T;t+=Part) {
            #pragma unroll
            for (int i=0;i<Part;i++) {
                auto &p=acc[t+i];
                cache[i][(lane+i*L)%32]=make_float4(p[0],p[1],p[2],p[3]);
            }
            __syncwarp();
            float a[32/L];
            #pragma unroll
            for (int i=0;i<32/L;i++)
                a[i]=reinterpret_cast<float *>(&cache[token][(sub+(i+token)*L)%32])[r];
            __syncwarp();
            #pragma unroll
            for (int step=16/L;step;step>>=1) {
                #pragma unroll
                for (int i=0;i<step;i++) a[i]+=a[i+step];
            }
            float v=a[0];
            #pragma unroll
            for (int mask=16;mask>=4*Part;mask>>=1)
                v+=__shfl_xor_sync(0xffffffff,v,mask);
            if (!sub && first+t+token<n) y[(first+t+token)*pitch+row+r]=v;
        }
    } else if (Swap) {
        // A pair of results uses complementary lanes after the first
        // butterfly; keep halving work while preserving the FP32 tree.
        #pragma unroll
        for (int k=1;k<R;k*=2) {
            #pragma unroll
            for (int t=0;t<T;t++) {
                #pragma unroll
                for (int r=0;r<R/(2*k);r++) {
                    int mask=16/k;
                    float a=acc[t][2*r],b=acc[t][2*r+1];
                    float recv=__shfl_xor_sync(0xffffffff,lane&mask?a:b,mask);
                    acc[t][r]=(lane&mask?b:a)+recv;
                }
            }
        }
        int r=__brev(lane>>(5-(31-__clz(R))))>>(__clz(R)+1);
        #pragma unroll
        for (int t=0;t<T;t++) {
            float v=acc[t][0];
            #pragma unroll
            for (int s=16/R;s;s>>=1) v+=__shfl_xor_sync(0xffffffff,v,s);
            if (!(lane%(32/R)) && first+t<n) y[(first+t)*pitch+row+r]=v;
        }
    } else {
        #pragma unroll
        for (int t=0;t<T;t++) {
            #pragma unroll
            for (int r=0;r<R;r++) {
                float v=warp_reduce(acc[t][r]);
                if (!lane && first+t<n) y[(first+t)*pitch+row+r]=v;
            }
        }
    }
}

#define F(NAME,R,T,V,O,S) \
extern "C" __global__ void NAME##_##R##_##T(const unsigned short *d,const unsigned *w, \
        const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,T,V,O,S>(d,w,x,y,blocks,rows,pitch,n); \
}
#if defined(FIVE_TEST) || defined(PANEL_TEST) || defined(NARROW_TEST) || defined(OCCUPY_TEST) || defined(SHARED_TAIL)
// Per byte lane, put the signed five-bit codes of words 0..4 in
// bits 7..3. The other 15 bits encode words 5..7 without padding.
template<bool Vec>
__device__ __forceinline__ void align_five(const unsigned *w,unsigned *dst,int plane) {
    int i=blockIdx.x*128+threadIdx.x;
    unsigned a[8];
    #pragma unroll
    for (int j=0;j<8;j++) {
        unsigned bits=weight_word(reinterpret_cast<const int *>(w),i,plane,j);
        a[j]=bits&0x1f1f1f1fu;
    }
    unsigned result[5];
    #pragma unroll
    for (int j=0;j<5;j++) result[j]=a[j]<<3;
    #pragma unroll
    for (int j=0;j<2;j++) {
        result[j*2]|=(a[j+5]>>2)&0x07070707u;
        result[j*2+1]|=(a[j+5]&0x03030303u)|((a[7]<<(2-j))&0x04040404u);
    }
    result[4]|=(a[7]>>2)&0x07070707u;
    if (Vec) reinterpret_cast<uint4 *>(dst)[i]=make_uint4(result[0],result[1],result[2],result[3]);
    else {
        #pragma unroll
        for (int j=0;j<4;j++) dst[i+j*plane]=result[j];
    }
    dst[i+4*plane]=result[4];
}
extern "C" __global__ void align_vec(const unsigned *w,unsigned *dst,int plane) {align_five<true>(w,dst,plane);}
extern "C" __global__ void align_plane(const unsigned *w,unsigned *dst,int plane) {align_five<false>(w,dst,plane);}
#define INPUT(T) \
extern "C" __global__ void input_##T(const Quant *src,Packed *dst,int blocks) { \
    int b=128*blockIdx.x+threadIdx.x; \
    auto &q=src[blockIdx.y]; \
    auto &p=dst[blockIdx.y^(b%32/(32/T))]; \
    p.lo[b]=make_int4(q.words[b],q.words[b+stride],q.words[b+2*stride],q.words[b+3*stride]); \
    p.hi[b]=make_int4(q.words[b+4*stride],q.words[b+5*stride],q.words[b+6*stride],q.words[b+7*stride]); \
    p.scale[b]=q.scale[b]*0.125f; \
}
INPUT(1)
INPUT(8)
INPUT(16)
#endif
#if defined(SHARED_TAIL)
// Match the 16-wide signed panel's reduction with half as many live
// accumulators. The longer FFN down projection benefits from a fifth CTA.
#define TAIL8(B,C) \
extern "C" __global__ __launch_bounds__(128,C) void tail8_##B( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,8,1,0,0,1,B,1,0,1,0,0,0,1,1,5,4>(d,w,x,y,blocks,rows,pitch,n); \
}
TAIL8(128,3)
TAIL8(384,5)
#elif defined(OCCUPY_TEST)
#define OCCUPY(B,W,C,V) \
extern "C" __global__ __launch_bounds__(W*32,C) void occupy_##B##_##W##_##C##_##V( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,16,1,0,0,1,B,1,0,1,0,0,V&1,1,1,5,W,V/2>(d,w,x,y,blocks,rows,pitch,n); \
}
#define OCCUPIED(B,W,C) OCCUPY(B,W,C,0) OCCUPY(B,W,C,1) OCCUPY(B,W,C,2) OCCUPY(B,W,C,3) \
    OCCUPY(B,W,C,4) OCCUPY(B,W,C,5) OCCUPY(B,W,C,6) OCCUPY(B,W,C,7)
#define WARP_SET(B) OCCUPIED(B,4,4) OCCUPIED(B,8,2) OCCUPIED(B,4,3)
WARP_SET(128)
WARP_SET(384)
#elif defined(FUSED_TEST)
// Each warp writes the same words the separate input_T kernel scatters.
// Skip the activation sum: signed five-word panels need no offset term.
__device__ __forceinline__ void pack_panel(Packed *out,int t,int col,float value,int shift) {
    int b=col/32,lane=col%32;
    auto &dst=out[t^((b%32)>>shift)];
    float peak=warp_reduce<true>(fabsf(value));
    if (!lane) dst.scale[b]=(peak/127.f)*0.125f;
    unsigned v=__float2int_rn(value*(peak?127.f/peak:0.f))&255;
    v|=__shfl_down_sync(0xffffffff,v,1)<<8;
    v|=__shfl_down_sync(0xffffffff,v,2)<<16;
    v=__shfl_sync(0xffffffff,v,(lane%8)*4);
    if (lane<8) {
        auto *words=lane<4?dst.lo:dst.hi;
        reinterpret_cast<unsigned *>(words+b)[lane%4]=v;
    }
}

extern "C" __global__ void panel_rms(float *x,const float *residual,const float *weight,
                                     Packed *out,int first,int shift) {
    int t=first+blockIdx.x,j=threadIdx.x;
    float v[16],ss=0;
    #pragma unroll
    for (int i=0;i<16;i++) {
        int col=j+i*256;
        v[i]=x[t*4096+col]+(residual?residual[blockIdx.x*4096+col]:0.f);
        x[t*4096+col]=v[i];
        ss+=v[i]*v[i];
    }
    float inv=rsqrtf(reduce(ss)/4096.f+1e-6f);
    #pragma unroll
    for (int i=0;i<16;i++) {
        int col=j+i*256;
        pack_panel(out,blockIdx.x,col,v[i]*inv*weight[col],shift);
    }
}

extern "C" __global__ void panel_gate(const float *ff,Packed *out,int shift) {
    int t=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    ff+=t*(2*FF);
    float g=ff[j];
    pack_panel(out,t,j,g/(1.f+expf(-g))*ff[j+FF],shift);
}
#elif defined(NARROW_TEST)
#define NARROW(T,B,V) \
extern "C" __global__ __launch_bounds__(128,T<=8?4:3) void narrow_##T##_##B##_##V( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<T==1?2:4,T,1,0,T!=8,1,B,1,0,1,0,0,V,T==8,true>(d,w,x,y,blocks,rows,pitch,n); \
}
#define TAILS(T) NARROW(T,128,0) NARROW(T,128,1) NARROW(T,384,0) NARROW(T,384,1)
TAILS(1)
TAILS(2)
TAILS(3)
TAILS(4)
TAILS(5)
TAILS(6)
TAILS(7)
TAILS(8)
TAILS(10)
TAILS(12)
TAILS(14)
#elif defined(FIVE_TEST)
#define FIVE(T,B,W,V) \
extern "C" __global__ __launch_bounds__(128,W) void five_##T##_##B##_##W##_##V( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,T,1,0,T==12 && (V&2),V&1,B,1,0,1,0,0,(V&4)!=0,T!=12 && (V&2),true>(d,w,x,y,blocks,rows,pitch,n); \
}
#define EIGHT(T,B,W) FIVE(T,B,W,0) FIVE(T,B,W,1) FIVE(T,B,W,2) FIVE(T,B,W,3) \
                     FIVE(T,B,W,4) FIVE(T,B,W,5) FIVE(T,B,W,6) FIVE(T,B,W,7)
#define FSET(B) EIGHT(16,B,3) EIGHT(12,B,3) EIGHT(8,B,4) EIGHT(8,B,3)
FSET(128)
FSET(384)
#elif defined(BUTTER_TEST) || defined(SHUFFLE_TEST) || defined(STAGE_TEST) || defined(PANEL_TEST) || defined(DRAFT_PANEL) || defined(VOCAB_TEST)
template<int T>
__device__ __forceinline__ void scatter_input(const Quant *src,Packed *dst) {
    int b=blockIdx.x*128+threadIdx.x;
    auto &q=src[blockIdx.y];
    auto &p=dst[blockIdx.y^(b%32/(32/T))];
    p.lo[b]=make_int4(q.words[b],q.words[b+stride],q.words[b+2*stride],q.words[b+3*stride]);
    p.hi[b]=make_int4(q.words[b+4*stride],q.words[b+5*stride],q.words[b+6*stride],q.words[b+7*stride]);
    p.scale[b]=q.scale[b];
    p.sum[b]=q.sum[b];
}
#define SCATTER(T) \
extern "C" __global__ void scatter_##T(const Quant *src,Packed *dst,int blocks) {scatter_input<T>(src,dst);}
SCATTER(8)
SCATTER(16)
#endif
#if defined(CONTEXT_TEST)
extern "C" __global__ void context_input(const float *data,FeaturePanel *dst,int start) {
    int t=blockIdx.y,j=blockIdx.x*256+threadIdx.x,b=j/32,lane=j%32;
    float v=data[(j/4096*cache_positions+start+t)*4096+j%4096];
    float peak=warp_reduce<true>(fabsf(v));
    auto &p=dst[t^((b%32)/2)];
    if (!lane) p.scale[b]=peak/127.f;
    unsigned word=__float2int_rn(v*(peak?127.f/peak:0.f))&255;
    word|=__shfl_down_sync(0xffffffff,word,1)<<8;
    word|=__shfl_down_sync(0xffffffff,word,2)<<16;
    if (!(lane&3)) reinterpret_cast<unsigned *>((lane<16?p.lo:p.hi)+b)[lane%16/4]=word;
}
extern "C" __global__ __launch_bounds__(128,4) void context_fc(
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) {
    fast_tile<4,16,1,0,0,0,640,1,0,1,0,0,0,1,0,8,4>(d,w,x,y,blocks,rows,pitch,n);
}
// Context queries are never read: only K needs rotation and V a copy.
extern "C" __global__ void context_kv(const int *state,const float *qkv,const float *norm,
                                      const float *phase,float *keys,float *values) {
    int t=blockIdx.y,h=blockIdx.x,j=threadIdx.x,p=state[0]+t;
    auto *head=qkv+t*6144+4096+h*128;
    float a=head[j],b=head[j+64];
    float inv=rsqrtf(reduce(__fmaf_rn(a,a,__fmul_rn(b,b)))/128.f+1e-6f);
    a*=inv*norm[128+j];
    b*=inv*norm[192+j];
    float cs=phase[p*128+j*2],sn=phase[p*128+j*2+1];
    int pos=(h*cache_positions+p)*128+j;
    keys[pos]=__fmaf_rn(a,cs,-__fmul_rn(b,sn));
    keys[pos+64]=__fmaf_rn(a,sn,__fmul_rn(b,cs));
    values[pos]=head[1024+j];
    values[pos+64]=head[1088+j];
}
#elif defined(DRAFT_PANEL)
#ifdef HALF_PANEL
constexpr int draft_tile=8;
#else
constexpr int draft_tile=16;
#endif
#define STAGE_DRAFT(B,Q) \
extern "C" __global__ __launch_bounds__(128,4) void draft_panel_##B##_##Q( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,draft_tile,1,0,0,0,B,1,0,1,0,0,0,1,0,Q,4>(d,w,x,y,blocks,rows,pitch,n); \
}
STAGE_DRAFT(128,4)
STAGE_DRAFT(384,4)
STAGE_DRAFT(128,8)
STAGE_DRAFT(384,8)
#elif defined(PANEL_TEST)
#define PANEL_VARIANT(B,R,W,C,V) \
extern "C" __global__ __launch_bounds__(W*32,C) void panel_##B##_##R##_##W##_##C##_##V( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,16,1,0,0,(V>=2 && (V&1)),B,1,0,1,0,0,(V==1 || V>=4),1,(V>=2),5,W>( \
        d,w,x,y,blocks,rows,pitch,n); \
}
#define VARS(B,R,W,C) PANEL_VARIANT(B,R,W,C,0) PANEL_VARIANT(B,R,W,C,1) \
    PANEL_VARIANT(B,R,W,C,2) PANEL_VARIANT(B,R,W,C,3) PANEL_VARIANT(B,R,W,C,4) PANEL_VARIANT(B,R,W,C,5)
#define PANELS(B) \
extern "C" __global__ __launch_bounds__(128,3) void direct_16_##B( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,16,1,0,0,0,B,1,0,1,0,0,0,1>(d,w,x,y,blocks,rows,pitch,n); \
} \
VARS(B,4,8,2) VARS(B,4,4,4) VARS(B,2,8,3) VARS(B,2,4,5)
PANELS(128)
PANELS(384)
#elif defined(STAGE_TEST)
#define STAGED(NAME,T,B,W,O,V) \
extern "C" __global__ __launch_bounds__(W*32,W==4?3:2) void NAME( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,T,1,(V&1),0,0,B,1,0,1,0,0,(V&2)!=0,1,0,5,O>(d,w,x,y,blocks,rows,pitch,n); \
}
#define STAGE(T,B,W,V) STAGED(stage_##T##_##B##_##W##_##V,T,B,W,W,V)
#define STAGES(T,B,W) STAGE(T,B,W,0) STAGE(T,B,W,1) STAGE(T,B,W,2) STAGE(T,B,W,3)
#define PANEL(T,B) STAGED(direct_##T##_##B,T,B,4,0,0) STAGES(T,B,4) STAGES(T,B,8)
PANEL(16,128)
PANEL(16,384)
PANEL(8,128)
PANEL(8,384)
#elif defined(SHUFFLE_TEST)
#define DRAFT(B,Q) \
extern "C" __global__ __launch_bounds__(128,3) void shuffled_##B##_##Q( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,16,1,0,0,0,B,1,0,1,0,0,0,1,0,Q>(d,w,x,y,blocks,rows,pitch,n); \
}
DRAFT(128,4)
DRAFT(384,4)
DRAFT(128,8)
DRAFT(384,8)
#elif defined(BUTTER_TEST)
#define BUTTER(T,R,B,W,V) \
extern "C" __global__ __launch_bounds__(128,W) void butter_##T##_##R##_##B##_##W##_##V( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,T,1,(V&1),0,0,B,1,0,1,0,0,(V&2)!=0,1>(d,w,x,y,blocks,rows,pitch,n); \
}
#define FOUR(T,R,B,W) BUTTER(T,R,B,W,0) BUTTER(T,R,B,W,1) BUTTER(T,R,B,W,2) BUTTER(T,R,B,W,3)
#define VARIANTS(B) FOUR(16,4,B,3) FOUR(16,4,B,2) FOUR(16,2,B,4) FOUR(8,4,B,4) FOUR(8,4,B,3) FOUR(8,8,B,2)
VARIANTS(128)
VARIANTS(384)
#elif defined(HEAD_TEST) || defined(VOCAB_TEST)
// Retain two ordered FMAs for each Q6_K group. The shifted variant
// evaluates 4*dot with signed bytes and compensates on the weight scale.
template<int T,int V,bool Scatter=false,int Warps=0,bool Mapped=false>
__device__ __forceinline__ void q6_head(const unsigned *__restrict__ meta,
        const unsigned *__restrict__ w,const Packed *__restrict__ x,float *__restrict__ y,int n,
        const int *map=nullptr,int pitch=151936) {
    constexpr int plane=151936*128;
    int row=(blockIdx.y*blockDim.x+threadIdx.x)/32*4;
    int lane=threadIdx.x%32,first=blockIdx.x*T;
    float acc[T][4]={};
    __shared__ Slab data[Warps?T:1];
    #pragma unroll 1
    for (int b=lane;b<128;b+=32) {
        if constexpr (Warps) {
            __syncthreads();
            #pragma unroll
            for (int j=0;j<T;j+=Warps) {
                int t=j+threadIdx.x/32;
                data[t].lo[lane]=x[first+t].lo[b];
                data[t].hi[lane]=x[first+t].hi[b];
                data[t].scale[lane]=x[first+t].scale[b];
            }
        }
        int a[4][8];
        float scale[4][2];
        #pragma unroll
        for (int r=0;r<4;r++) {
            int i=(Mapped?map[row+r]:row+r)*128+b;
            unsigned d=meta[i];
            float base=from_half(d&65535);
            #pragma unroll
            for (int k=0;k<2;k++) {
                scale[r][k]=base*(signed char)(d>>(16+k*8))*(V&1?0.25f:1.f);
                unsigned z=w[i+(4+k)*plane];
                #pragma unroll
                for (int j=0;j<4;j++) {
                    unsigned pair=w[i+j*plane];
                    if (V&1) {
                        unsigned low=k?pair>>2:pair<<2;
                        a[r][4*k+j]=(low&0x3c3c3c3cu)|((z<<(6-j*2))&0xc0c0c0c0u);
                    } else {
                        unsigned hi=(z>>(j*2))&0x03030303u;
                        unsigned lo=(pair>>(4*k))&0x0f0f0f0fu;
                        a[r][4*k+j]=lo|(hi<<4)|((hi&0x02020202u)*0x60u);
                    }
                }
            }
        }
        if constexpr (Warps) __syncthreads();
        #pragma unroll
        for (int t=0;t<T;t++) {
            int4 lo=Warps?data[t].lo[lane]:x[first+t].lo[b];
            int4 hi=Warps?data[t].hi[lane]:x[first+t].hi[b];
            int z[]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
            float factor=Warps?data[t].scale[lane]:x[first+t].scale[b];
            #pragma unroll
            for (int r=0;r<4;r++) {
                #pragma unroll
                for (int k=0;k<2;k++) {
                    int dot=V&2?0x4b400000:0;
                    #pragma unroll
                    for (int j=0;j<4;j++) {
                        int l=4*k+j;
                        asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(dot):"r"(a[r][l]),"r"(z[l]),"r"(dot));
                    }
                    float value=V&2?__int_as_float(dot)-12582912.f:float(dot);
                    acc[t][r]=fmaf(value,scale[r][k]*factor,acc[t][r]);
                }
            }
        }
    }
    if constexpr (Scatter) {
        constexpr int L=32/T;
        fold_tokens<T/2,L,4>(acc);
        int token=first+lane/L;
        #pragma unroll
        for (int r=0;r<4;r++) {
            float v=acc[0][r];
            #pragma unroll
            for (int s=L/2;s;s/=2) v+=__shfl_xor_sync(0xffffffff,v,s);
            if (!(lane%L) && token<n) y[token*pitch+row+r]=v;
        }
    } else {
        #pragma unroll
        for (int t=0;t<T;t++) {
            #pragma unroll
            for (int r=0;r<4;r++) {
                float v=warp_reduce(acc[t][r]);
                if (!lane && first+t<n) y[(first+t)*151936+row+r]=v;
            }
        }
    }
}
#ifdef VOCAB_TEST
#define MAPPED(T,V) \
extern "C" __global__ __launch_bounds__(128,3) void mapped_##T( \
        const unsigned *d,const unsigned *w,const Packed *x,float *y,const int *map,int rows,int n) { \
    q6_head<T,V,true,4,true>(d,w,x,y,n,map,rows); \
}
MAPPED(8,1)
MAPPED(16,2)
#define VOCAB(T,W,C,V,S) \
extern "C" __global__ __launch_bounds__(32*W,C) void vocab_##T##_##W##_##C##_##V##_##S( \
        const unsigned *d,const unsigned *w,const Packed *x,float *y,int blocks,int rows,int pitch,int n) { \
    q6_head<T,V,true,W*S>(d,w,x,y,n); \
}
#define BOTH(T,W,C,V) VOCAB(T,W,C,V,0) VOCAB(T,W,C,V,1)
#define VARIANTS6(T,W,C) BOTH(T,W,C,0) BOTH(T,W,C,1) BOTH(T,W,C,2) BOTH(T,W,C,3)
#define ALL6(T) VARIANTS6(T,4,3) VARIANTS6(T,4,4) VARIANTS6(T,8,2)
ALL6(8)
ALL6(16)
#else
#define HEAD(T,W,V) \
extern "C" __global__ __launch_bounds__(128,W) void head_##T##_##W##_##V( \
        const unsigned *d,const unsigned *w,const Packed *x,float *y,int blocks,int rows,int pitch,int n) { \
    q6_head<T,V>(d,w,x,y,n); \
}
#define HEADS4(T,W) HEAD(T,W,0) HEAD(T,W,1) HEAD(T,W,2) HEAD(T,W,3)
HEADS4(8,4)
HEADS4(8,3)
HEADS4(12,3)
HEADS4(16,3)
#endif
#elif defined(OCCUPY_TEST) || defined(FUSED_TEST) || defined(NARROW_TEST) || defined(FIVE_TEST) || defined(SHARED_TAIL)
// Definitions above use the aligned layout without an input scatter.
#elif defined(BIASED_TEST)
#define BIAS(T,R,B,W,V) \
extern "C" __global__ __launch_bounds__(128,W) void biased_##T##_##R##_##B##_##W##_##V( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,T,1,(V&1),(V&2)!=0,0,B,1,0,1,0,0,1>(d,w,x,y,blocks,rows,pitch,n); \
}
#define B4(T,R,B,W) BIAS(T,R,B,W,0) BIAS(T,R,B,W,1) BIAS(T,R,B,W,2) BIAS(T,R,B,W,3)
#define BSET(B) B4(16,4,B,3) B4(16,4,B,2) B4(8,4,B,4) B4(8,4,B,3) B4(12,4,B,3) B4(8,8,B,2) B4(16,2,B,4)
BSET(128)
BSET(384)
#elif defined(REDUCE_TEST)
#define REDUCE(T,B,W,P) \
extern "C" __global__ __launch_bounds__(128,W) void reduce_##T##_##B##_##W##_##P( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,T,1,0,0,0,B,1,0,1,0,P>(d,w,x,y,blocks,rows,pitch,n); \
}
#define PARTS(T,B,W) REDUCE(T,B,W,0) REDUCE(T,B,W,2) REDUCE(T,B,W,4) REDUCE(T,B,W,8)
PARTS(16,128,3)
PARTS(16,384,3)
PARTS(8,128,4)
PARTS(8,384,4)
#elif defined(CACHE_TEST)
template<int L>
__device__ __forceinline__ void cache_pack(const Quant *src,Slab *dst,int blocks) {
    int b=128*blockIdx.x+threadIdx.x,t=blockIdx.y,lane=b%32;
    auto &q=src[t];
    auto &p=dst[slab_index<L>(t,b,blocks)];
    int4 lo=make_int4(q.words[b],q.words[b+stride],q.words[b+2*stride],q.words[b+3*stride]);
    int4 hi=make_int4(q.words[b+4*stride],q.words[b+5*stride],q.words[b+6*stride],q.words[b+7*stride]);
    if (!L) {
        auto &out=reinterpret_cast<Packed *>(dst)[t];
        out.lo[b]=lo;
        out.hi[b]=hi;
        out.scale[b]=q.scale[b];
    } else {
        p.lo[lane]=lo;
        p.hi[lane]=hi;
        p.scale[lane]=q.scale[b];
    }
}
#define CACHE(T,B,W,L) \
extern "C" __global__ __launch_bounds__(128,W) void cache_##T##_##B##_##W##_##L( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<4,T,1,0,0,0,B,1,0,1,L>(d,w,x,y,blocks,rows,pitch,n); \
}
#define SET(L) \
extern "C" __global__ void pack_##L(const Quant *src,Slab *dst,int blocks) { cache_pack<L>(src,dst,blocks); } \
CACHE(16,128,3,L) CACHE(16,384,3,L) CACHE(8,128,4,L) CACHE(8,384,4,L) CACHE(8,128,3,L) CACHE(8,384,3,L)
SET(0)
SET(1)
SET(2)
SET(3)
SET(4)
#elif defined(PERMUTE)
#define SIGN(T,R,B,W,S,U) \
extern "C" __global__ __launch_bounds__(128,W) void perm_##T##_##R##_##B##_##W##_##S##_##U( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,T,1,0,S,0,B,1,1,U>(d,w,x,y,blocks,rows,pitch,n); \
}
#define FOLD(T,R,B,W) SIGN(T,R,B,W,0,1) SIGN(T,R,B,W,1,1) SIGN(T,R,B,W,0,2) SIGN(T,R,B,W,1,2)
#define PERMS(B) FOLD(16,4,B,3) FOLD(8,4,B,4) FOLD(8,8,B,2) FOLD(16,2,B,4)
PERMS(128)
PERMS(384)
#elif defined(TUNE)
#define LIMIT(T,R,B,W,O,S,A) \
extern "C" __global__ __launch_bounds__(128,W) void tune_##T##_##R##_##B##_##W##_##O##_##S##_##A( \
        const unsigned short *d,const unsigned *w,const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,T,1,O,S,0,B,A>(d,w,x,y,blocks,rows,pitch,n); \
}
#define TUNEPAIR(T,R,B,W,A) LIMIT(T,R,B,W,0,0,A) LIMIT(T,R,B,W,1,1,A)
#define REG(T,R,B,W) TUNEPAIR(T,R,B,W,1) TUNEPAIR(T,R,B,W,8) TUNEPAIR(T,R,B,W,32)
#define TEST(B) REG(16,4,B,4) REG(16,4,B,3) REG(8,4,B,5) REG(8,4,B,4) REG(8,8,B,3)
TEST(128)
TEST(384)
#elif defined(WIDE_KERNELS)
#define APPLY(T,B,R,O,S) \
extern "C" __global__ void grouped_##T##_##B(const unsigned short *d,const unsigned *w, \
        const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,T,1,O,S,1,B>(d,w,x,y,blocks,rows,pitch,n); \
}
#define TWO(T,R,O,S) APPLY(T,128,R,O,S) APPLY(T,384,R,O,S)
TWO(1,2,1,0)
TWO(2,4,1,0)
TWO(3,4,1,0)
TWO(4,4,1,0)
TWO(5,4,1,0)
TWO(6,4,1,0)
TWO(7,4,1,1)
TWO(8,4,1,1)
TWO(10,4,1,1)
TWO(12,4,1,1)
TWO(14,4,0,0)
TWO(16,4,0,0)
#elif defined(SHARED_ONLY)
// One warp expands a compressed row for all other warps using it.
// Every consumer keeps the original group order and FP32 accumulator.
struct alignas(16) Expanded {
    int4 low[32],high[32];
    float scale[32];
};
template<int T,int W,int K,bool Raw>
__device__ __forceinline__ void shared_tile(const unsigned short *__restrict__ d,
        const unsigned *__restrict__ w,const Packed *__restrict__ x,float *__restrict__ y,
        int blocks,int rows,int pitch,int n) {
    constexpr int R=4;
    __shared__ Expanded cache[K][R];
    int row=blockIdx.y*R,lane=threadIdx.x%32,warp=threadIdx.x/32;
    int first=(blockIdx.x*W+warp)*T;
    int plane=blocks*rows;
    float acc[T][R]={};
    for (int b=lane;b<blocks;b+=32*K) {
        #pragma unroll
        for (int l=0;l<K*R/W;l++) {
            int idx=warp+l*W,r=idx%R,k=idx/R;
            int i=(row+r)*blocks+b+k*32;
            auto &s=cache[k][r];
            uint4 v=reinterpret_cast<const uint4 *>(w)[i];
            unsigned pair[4]={v.x,v.y,v.z,v.w},high=w[i+4*plane];
            int a[8];
            #pragma unroll
            for (int j=0;j<8;j++) {
                unsigned lo=(pair[j%4]>>(4*(j/4)))&0x0f0f0f0fu;
                if (Raw) a[j]=lo|(((~high>>j)&0x01010101u)*0xf0u);
                else a[j]=lo|((j<=4 ? high<<(4-j) : high>>(j-4))&0x10101010u);
            }
            s.low[lane]=make_int4(a[0],a[1],a[2],a[3]);
            s.high[lane]=make_int4(a[4],a[5],a[6],a[7]);
            s.scale[lane]=from_half(d[i]);
        }
        __syncthreads();
        #pragma unroll 1
        for (int k=0;k<K;k++) {
            int4 low[R],high[R];
            float scale[R];
            #pragma unroll
            for (int r=0;r<R;r++) {
                low[r]=cache[k][r].low[lane];
                high[r]=cache[k][r].high[lane];
                scale[r]=cache[k][r].scale[lane];
            }
            #pragma unroll
            for (int t=0;t<T;t++) {
                auto &p=x[first+t];
                int g=b+k*32;
                int4 v=p.lo[g],u=p.hi[g];
                int init=Raw?0:-16*p.sum[g];
                #pragma unroll
                for (int r=0;r<R;r++) {
                    int z=init;
                    #define D(a,b) asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(z):"r"(a),"r"(b),"r"(z))
                    D(low[r].x,v.x); D(low[r].y,v.y); D(low[r].z,v.z); D(low[r].w,v.w);
                    D(high[r].x,u.x); D(high[r].y,u.y); D(high[r].z,u.z); D(high[r].w,u.w);
                    #undef D
                    acc[t][r]=fmaf(float(z),scale[r]*p.scale[g],acc[t][r]);
                }
            }
        }
        __syncthreads();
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
#define SHARE(T,W,K,A) \
extern "C" __global__ void shared_##T##_##W##_##K##_##A(const unsigned short *d,const unsigned *w, \
        const Packed *x,float *y,int blocks,int rows,int pitch,int n) { \
    shared_tile<T,W,K,A>(d,w,x,y,blocks,rows,pitch,n); \
}
#define PAIR(T,W,K) SHARE(T,W,K,0) SHARE(T,W,K,1)
#define GROUPS(T,W) PAIR(T,W,1) PAIR(T,W,2) PAIR(T,W,4)
GROUPS(8,2)
GROUPS(8,4)
GROUPS(16,2)
GROUPS(16,4)
PAIR(8,8,2)
PAIR(8,8,4)
#elif !defined(BANK_ONLY)
#define SHAPE(R,T) F(fast,R,T,0,0,0) F(vec,R,T,1,0,0) F(bias,R,T,1,1,0) \
                   F(fold,R,T,1,1,1) F(merge,R,T,0,0,1)
SHAPE(4,8)
SHAPE(4,16)
SHAPE(8,8)
SHAPE(8,4)
SHAPE(4,4)
F(bias,4,5,1,1,0)
F(bias,4,6,1,1,0)
F(bias,4,7,1,1,0)
F(vec,4,10,1,0,0)
F(vec,4,12,1,0,0)
F(vec,4,14,1,0,0)
#else
#define G(NAME,R,T,B,O,S) \
extern "C" __global__ void NAME##_##R##_##T##_##B(const unsigned short *d,const unsigned *w, \
        const void *x,float *y,int blocks,int rows,int pitch,int n) { \
    fast_tile<R,T,1,O,S,1,B>(d,w,x,y,blocks,rows,pitch,n); \
}
#define BANK(R,T,B) G(shift,R,T,B,1,0) G(sign,R,T,B,0,0) G(part,R,T,B,1,1)
#define BOTH(R,T) BANK(R,T,128) BANK(R,T,384)
BOTH(4,16)
BOTH(4,8)
BOTH(4,4)
BOTH(8,4)
BOTH(8,8)
BOTH(2,16)
#endif
