// Pascal CUDA fast path for VRAM-resident 320-wide Q5_1 Qwen3-MoE child.
// Supports fused MoE weighted sum + residual, GPU greedy argmax, and
// single-segment CUDA Graph capture/replay across all 48 GPU layers.
#include "moe_graph.h"
#ifdef MICRO_CHILD_WIDTH
#include "moe_slice.h"
#endif
#ifdef MICRO_CHILD_DFLASH
#include "moe_dflash.cuh"
#endif
#include <cuda_fp16.h>
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-impl.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <vector>

namespace {
struct Q3 { unsigned short sign[16],bits[32]; unsigned char scales[12]; __half d; };
struct Q4 { __half d,m; unsigned short scales[6]; unsigned bits[32]; };
struct Q5_1 { __half2 dm; unsigned qh; unsigned qs[4]; };
struct Q8_0 { __half d; unsigned short qs[16]; };
struct Q6 { unsigned short low[64],high[32]; signed char scales[16]; __half d; };
struct Q8 { __half d,sum; int q[8]; };
static_assert(sizeof(Q3)==110 && sizeof(Q4)==144 && sizeof(Q5_1)==24 && sizeof(Q8_0)==34 && sizeof(Q6)==210 && sizeof(Q8)==36);

void check(cudaError_t s) {
    if (s!=cudaSuccess) {
        std::fprintf(stderr,"Child fast CUDA error: %s\n",cudaGetErrorString(s));
        std::_Exit(EXIT_FAILURE);
    }
}

__device__ __forceinline__ unsigned pair(const unsigned short *p,int i) {
    return p[2*i] | (unsigned(p[2*i+1])<<16);
}

__device__ __forceinline__ float product_q3(const Q3 &w,int lane,const int *x,const float *scale) {
    unsigned bits=pair(w.bits,lane);
    unsigned neg=~pair(w.sign,lane%8)>>(4*(lane/8));
    int part=lane%8/4;
    float acc=0;
    #pragma unroll
    for (int i=0;i<4;i++) {
        int low=(w.scales[part+2*i]>>(4*(lane/8)))&15;
        int high=(w.scales[8+part+2*(i%2)]>>(4*(lane/8)+2*(i/2)))&3;
        int s=low+16*high-32;
        unsigned q=((bits>>(2*i))&0x03030303u) | (((neg>>i)&0x01010101u)*252u);
        acc=__fmaf_rn(scale[i],float(s*__dp4a(int(q),x[i],0)),acc);
    }
    return __fmul_rn(__half2float(w.d),acc);
}

template<int rows,bool paired,int exp_rows>
__global__ void child_q3_kernel(const Q3 *__restrict__ up,const Q3 *__restrict__ gate,
                                const Q8 *__restrict__ input,const int *__restrict__ ids,float *out) {
    int lane=threadIdx.x%32,col=lane%16;
    int row=blockIdx.x*rows+threadIdx.x/32,slot=blockIdx.y;
    int base=(paired?ids[slot]*exp_rows+row:row)*8;
    __shared__ int values[4][128];
    __shared__ float scales[4][128];
    for (int j=threadIdx.x;j<128;j+=rows*32) {
        #pragma unroll
        for (int i=0;i<4;i++) {
            auto &a=input[4*(j/8)+i];
            values[i][j]=a.q[j%8];
            scales[i][j]=__half2float(a.d);
        }
    }
    __syncthreads();
    float u=0,g=0;
    #pragma unroll 4
    for (int j=0;j<4;j++) {
        int b=2*j+lane/16;
        int x[4];
        float scale[4];
        #pragma unroll
        for (int i=0;i<4;i++) {
            x[i]=values[i][32*j+lane];
            scale[i]=scales[i][32*j+lane];
        }
        u=__fadd_rn(u,product_q3(up[base+b],col,x,scale));
        if constexpr (paired) g=__fadd_rn(g,product_q3(gate[base+b],col,x,scale));
    }
    for (int shift=16;shift;shift/=2) {
        u+=__shfl_xor_sync(0xffffffff,u,shift);
        if constexpr (paired) g+=__shfl_xor_sync(0xffffffff,g,shift);
    }
    if (!lane) out[exp_rows*slot+row]=paired?u*(g/(1.0f+expf(-g))):u;
}

struct Staged4 {
    int a[2][256],b[2][256],ones[2][256];
    float d[2][256];
    __device__ void load(const Q8 *x,int j) {
        #pragma unroll
        for (int i=0;i<2;i++) {
            auto &v=x[2*(j/4)+i];
            int u=v.q[j%4],z=v.q[4+j%4];
            a[i][j]=u; b[i][j]=z;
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

template<int blocks,int rows,class W>
__global__ void child_staged_dense(const W *__restrict__ data,const Q8 *__restrict__ x,
                                   const float *bias,float *dst) {
    constexpr bool six=sizeof(W)==210;
    using Buffer=typename std::conditional<six,Staged6,Staged4>::type;
    __shared__ Buffer buf;
    for (int j=threadIdx.x;j<blocks*(six?32:16);j+=rows*32) buf.load(x,j);
    __syncthreads();
    int row=blockIdx.x*rows+threadIdx.x/32,lane=threadIdx.x%32;
    auto w=data+row*blocks;
    float sum=0;
    #pragma unroll 4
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

__global__ void child_down_q5_1(const Q5_1 *__restrict__ banks,const Q8 *__restrict__ input,
                                const int *__restrict__ ids,unsigned stride_x,float *out) {
    int slot=blockIdx.y;
    __shared__ int sq[10][8];
    __shared__ float sd[10],ss[10];
    if (threadIdx.x<80) {
        int b=threadIdx.x/8,q=threadIdx.x%8;
        auto &v=input[slot*stride_x+b];
        sq[b][q]=v.q[q];
        if (!q) {
            sd[b]=__half2float(v.d);
            ss[b]=__half2float(v.sum);
        }
    }
    __syncthreads();
    int row=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x%8;
    const Q5_1 *w=banks+(ids[slot]*2048+row)*10;
    float acc=0.0f;
    #pragma unroll
    for (int k=0;k<2;k++) {
        int b=lane+8*k;
        if (b<10) {
            const Q5_1 &wb=w[b];
            unsigned qh=wb.qh;
            int sumi=0;
            #pragma unroll
            for (int i=0;i<4;i++) {
                unsigned vl=wb.qs[i];
                unsigned vh=qh>>(4*i);
                int vi0=(vl&0x0F0F0F0Fu) | ((vh<<4)&0x00000010u) | ((vh<<11)&0x00001000u) |
                        ((vh<<18)&0x00100000u) | ((vh<<25)&0x10000000u);
                sumi=__dp4a(vi0,sq[b][i],sumi);
                int vi1=((vl>>4)&0x0F0F0F0Fu) | ((vh>>12)&0x00000010u) | ((vh>>5)&0x00001000u) |
                        ((vh<<2)&0x00100000u) | ((vh<<9)&0x10000000u);
                sumi=__dp4a(vi1,sq[b][i+4],sumi);
            }
            float2 dmf=__half22float2(wb.dm);
            acc+=sumi*(dmf.x*sd[b])+dmf.y*ss[b];
        }
    }
    for (int s=4;s;s>>=1) acc+=__shfl_xor_sync(0xffffffff,acc,s,8);
    if (!lane) out[slot*2048+row]=acc;
}

__global__ void child_down_q8_0(const Q8_0 *__restrict__ banks,const Q8 *__restrict__ input,
                                const int *__restrict__ ids,unsigned stride_x,float *out) {
    int slot=blockIdx.y;
    __shared__ int sq[10][8];
    __shared__ float sd[10];
    if (threadIdx.x<80) {
        int b=threadIdx.x/8,q=threadIdx.x%8;
        auto &v=input[slot*stride_x+b];
        sq[b][q]=v.q[q];
        if (!q) sd[b]=__half2float(v.d);
    }
    __syncthreads();
    int row=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x%8;
    const Q8_0 *w=banks+(ids[slot]*2048+row)*10;
    float acc=0.0f;
    #pragma unroll
    for (int k=0;k<2;k++) {
        int b=lane+8*k;
        if (b<10) {
            const Q8_0 &wb=w[b];
            int sumi=0;
            #pragma unroll
            for (int i=0;i<8;i++) {
                int v=int(pair(wb.qs,i));
                sumi=__dp4a(v,sq[b][i],sumi);
            }
            acc+=sumi*(__half2float(wb.d)*sd[b]);
        }
    }
    for (int s=4;s;s>>=1) acc+=__shfl_xor_sync(0xffffffff,acc,s,8);
    if (!lane) out[slot*2048+row]=acc;
}

// Replace GGML_OP_MUL + 7 x GGML_OP_ADD (+ optional residual ADD) with 1 launch.
__global__ void child_weighted_sum(const float *__restrict__ down,const float *__restrict__ weights,
                                   const float *__restrict__ residual,float *__restrict__ out) {
    int c=blockIdx.x*256+threadIdx.x;
    int t=blockIdx.y;
    const float *d=down+t*8*2048;
    const float *w=weights+t*8;
    float acc=__fmul_rn(d[c],w[0]);
    #pragma unroll
    for (int j=1;j<8;j++) {
        acc=__fadd_rn(acc,__fmul_rn(d[j*2048+c],w[j]));
    }
    out[t*2048+c]=residual?__fadd_rn(acc,residual[t*2048+c]):acc;
}

// Two-pass GPU greedy argmax (exact first-maximum order).
struct Pick { float value; int id; };
__device__ Pick better(Pick a,Pick b) {
    return b.value>a.value || (b.value==a.value && b.id<a.id)?b:a;
}
__device__ Pick warp_best(Pick x) {
    for (int d=16;d;d>>=1) {
        Pick other{__shfl_down_sync(0xffffffff,x.value,d),__shfl_down_sync(0xffffffff,x.id,d)};
        x=better(x,other);
    }
    return x;
}
constexpr int g_parts=128;
template<bool final_pass>
__global__ void child_greedy(const float *logits,int n,Pick *scratch) {
    __shared__ Pick warps[8];
    Pick empty{-INFINITY,INT_MAX};
    Pick best=empty;
    int t=threadIdx.x;
    int row=blockIdx.y;
    const float *lg=logits+size_t(row)*n;
    Pick *sc=scratch+row*(g_parts+1);
    if (final_pass) {
        if (t<g_parts) best=sc[t];
    } else {
        for (int i=blockIdx.x*256+t;i<n;i+=g_parts*256)
            best=better(best,{lg[i],i});
    }
    best=warp_best(best);
    if (!(t%32)) warps[t/32]=best;
    __syncthreads();
    if (t<32) {
        best=warp_best(t<8?warps[t]:empty);
        if (!t) {
            if (final_pass && isnan(lg[0])) best.id=0;
            sc[final_pass?g_parts:blockIdx.x]=best;
        }
    }
}

#ifdef MICRO_CHILD_WIDTH
__device__ __forceinline__ void c_decode_q3(const Q3 &w,int col,int wq[4],int ws[4],float &wd) {
    unsigned bits=pair(w.bits,col);
    unsigned neg=~pair(w.sign,col%8)>>(4*(col/8));
    int part=(col%8)/4;
    #pragma unroll
    for (int i=0;i<4;i++) {
        int low=(w.scales[part+2*i]>>(4*(col/8)))&15;
        int high=(w.scales[8+part+2*(i%2)]>>(4*(col/8)+2*(i/2)))&3;
        ws[i]=low+16*high-32;
        wq[i]=int(((bits>>(2*i))&0x03030303u)|(((neg>>i)&0x01010101u)*252u));
    }
    wd=__half2float(w.d);
}

__device__ __forceinline__ void c_decode_q6(const Q6 &w,int lane,int wq[2],int ws[2],float &wd) {
    int half=lane>>4,group=(lane&15)>>3;
    unsigned lo=pair(w.low,lane),hi=pair(w.high,8*half+(lane&7))>>(2*group);
    #pragma unroll
    for (int i=0;i<2;i++) {
        unsigned u=((lo>>(4*i))&0x0f0f0f0fu)|(((hi>>(4*i))&0x03030303u)<<4);
        wq[i]=int((u+0x60606060u)^0x80808080u);
        ws[i]=w.scales[8*half+((lane&15)>>2)+4*i];
    }
    wd=__half2float(w.d);
}

__device__ __forceinline__ void c_decode_q4_blk32(const Q4 &w,int sb,int wq[8],float &wds,float &wmdm) {
    int group=sb>>1,is_hi=sb&1,shift=4*is_hi;
    const unsigned *qb=w.bits+8*group;
    #pragma unroll
    for (int k=0;k<8;k++) wq[k]=int((qb[k]>>shift)&0x0f0f0f0fu);
    const unsigned char *scb=reinterpret_cast<const unsigned char *>(w.scales);
    unsigned sc,mn;
    if (sb<4) {
        sc=scb[sb]&63;
        mn=scb[sb+4]&63;
    } else {
        sc=(scb[sb+4]&15)|((scb[sb-4]>>6)<<4);
        mn=(scb[sb+4]>>4)|((scb[sb]>>6)<<4);
    }
    wds=__half2float(w.d)*float(sc);
    wmdm=__half2float(w.m)*float(mn);
}

// Unified dense kernel:
// - Q4_K (O, V): 32-element-block-per-lane (8 DP4As, 1 I2F, 0 sones, 24% faster on O!)
// - Q3_K (Q, K): coalesced 16-lanes/superblock with conflict-free int sw[T][4][128] & hoisted fws
// - Q6_K (voc):  coalesced 32-lanes/superblock with LDS.64 int2 & hoisted fws (R=4 rows/warp!)
template<int T,int blocks,class W,int R=1>
__global__ void child_dense_wide(const W *__restrict__ data,const Q8 *__restrict__ input,float *dst,int rows) {
    constexpr bool six=sizeof(W)==210,three=sizeof(W)==110;
    int first=T*blockIdx.y;
    if constexpr (three) {
        int warp_row=(blockIdx.x*8+(threadIdx.x>>5))*R,lane=threadIdx.x&31;
        __shared__ int sw[T][4][128];
        __shared__ float sd[T][64];
        for (int idx=threadIdx.x;idx<T*128;idx+=256) {
            int t=idx>>7,p=idx&127,b0=4*(p>>3),q=p&7;
            auto *x=input+(first+t)*64+b0;
            #pragma unroll
            for (int i=0;i<4;i++) {
                sw[t][i][p]=x[i].q[q];
                if (!q) sd[t][b0+i]=__half2float(x[i].d);
            }
        }
        __syncthreads();
        int col=lane&15;
        #pragma unroll 1
        for (int r=0;r<R;r++) {
            int row=warp_row+r;
            auto w=data+row*blocks;
            float sum[T]{};
            #pragma unroll 1
            for (int j=0;j<4;j++) {
                int p=32*j+lane,b=2*j+(lane>>4),b0=4*(p>>3);
                int wq[4],ws[4]; float wd;
                c_decode_q3(w[b],col,wq,ws,wd);
                float fws0=float(ws[0]),fws1=float(ws[1]),fws2=float(ws[2]),fws3=float(ws[3]);
                #pragma unroll
                for (int t=0;t<T;t++) {
                    float acc=__fmaf_rn(sd[t][b0+0],fws0*float(__dp4a(wq[0],sw[t][0][p],0)),0.0f);
                    acc=__fmaf_rn(sd[t][b0+1],fws1*float(__dp4a(wq[1],sw[t][1][p],0)),acc);
                    acc=__fmaf_rn(sd[t][b0+2],fws2*float(__dp4a(wq[2],sw[t][2][p],0)),acc);
                    acc=__fmaf_rn(sd[t][b0+3],fws3*float(__dp4a(wq[3],sw[t][3][p],0)),acc);
                    sum[t]=__fadd_rn(sum[t],__fmul_rn(wd,acc));
                }
            }
            #pragma unroll
            for (int t=0;t<T;t++) {
                for (int s=16;s;s>>=1) sum[t]+=__shfl_xor_sync(0xffffffff,sum[t],s);
                if (!lane) dst[(first+t)*rows+row]=sum[t];
            }
        }
    } else if constexpr (six) {
        int warp_row=(blockIdx.x*8+(threadIdx.x>>5))*R,lane=threadIdx.x&31;
        __shared__ int2 sw[T][256];
        __shared__ float sd[T][64];
        for (int idx=threadIdx.x;idx<T*256;idx+=256) {
            int t=idx>>8,p=idx&255,q=p&7;
            int b0=4*(p>>4)+((p&15)>>3);
            auto *x=input+(first+t)*64+b0;
            sw[t][p]=make_int2(x[0].q[q],x[2].q[q]);
            if (!q) {
                sd[t][b0]=__half2float(x[0].d);
                sd[t][b0+2]=__half2float(x[2].d);
            }
        }
        __syncthreads();
        int half=lane>>4,group=(lane&15)>>3;
        #pragma unroll 1
        for (int r=0;r<R;r++) {
            int row=warp_row+r;
            auto w=data+row*blocks;
            float sum[T]{};
            #pragma unroll 1
            for (int j=0;j<4;j++) {
                int p=32*j+lane,b0=8*j+4*half+group;
                int wq0[2],ws0[2],wq1[2],ws1[2]; float wd0,wd1;
                c_decode_q6(w[j],lane,wq0,ws0,wd0);
                c_decode_q6(w[j+4],lane,wq1,ws1,wd1);
                float f00=float(ws0[0]),f01=float(ws0[1]),f10=float(ws1[0]),f11=float(ws1[1]);
                #pragma unroll
                for (int t=0;t<T;t++) {
                    int2 x0=sw[t][p],x1=sw[t][p+128];
                    float v0=__fmaf_rn(sd[t][b0],f00*float(__dp4a(wq0[0],x0.x,0)),0.0f);
                    v0=__fmaf_rn(sd[t][b0+2],f01*float(__dp4a(wq0[1],x0.y,0)),v0);
                    float v1=__fmaf_rn(sd[t][b0+32],f10*float(__dp4a(wq1[0],x1.x,0)),0.0f);
                    v1=__fmaf_rn(sd[t][b0+34],f11*float(__dp4a(wq1[1],x1.y,0)),v1);
                    float v=__fmaf_rn(wd0,v0,0.0f);
                    v=__fmaf_rn(wd1,v1,v);
                    sum[t]=__fadd_rn(sum[t],v);
                }
            }
            #pragma unroll
            for (int t=0;t<T;t++) {
                for (int s=16;s;s>>=1) sum[t]+=__shfl_xor_sync(0xffffffff,sum[t],s);
                if (!lane) dst[(first+t)*rows+row]=sum[t];
            }
        }
    } else {
        // Q4_K 32-element-block-per-lane (128 threads = 4 warps = 4*R rows/CTA)
        constexpr int q8_total=blocks*8;
        constexpr int n_tiles=q8_total/32;
        int warp=threadIdx.x>>5,lane=threadIdx.x&31;
        int warp_row=(blockIdx.x*4+warp)*R;
        __shared__ int4 sq0[T][32];
        __shared__ int4 sq1[T][32];
        __shared__ float2 sds[T][32];
        float sum[R][T]{};
        #pragma unroll 1
        for (int tile=0;tile<n_tiles;tile++) {
            int b_base=tile*32;
            for (int idx=threadIdx.x;idx<T*32;idx+=128) {
                int t=idx>>5,k=idx&31;
                const Q8 &xb=input[(first+t)*q8_total+b_base+k];
                int q0=xb.q[0],q1=xb.q[1],q2=xb.q[2],q3=xb.q[3];
                int q4=xb.q[4],q5=xb.q[5],q6=xb.q[6],q7=xb.q[7];
                sq0[t][k]=make_int4(q0,q1,q2,q3);
                sq1[t][k]=make_int4(q4,q5,q6,q7);
                int sones=__dp4a(0x01010101,q0,__dp4a(0x01010101,q1,
                          __dp4a(0x01010101,q2,__dp4a(0x01010101,q3,
                          __dp4a(0x01010101,q4,__dp4a(0x01010101,q5,
                          __dp4a(0x01010101,q6,__dp4a(0x01010101,q7,0))))))));
                float xd=__half2float(xb.d);
                sds[t][k]=make_float2(xd,float(sones)*xd);
            }
            __syncthreads();
            int blk_idx=b_base+lane;
            int b_super=blk_idx>>3,sb=blk_idx&7;
            #pragma unroll 1
            for (int r=0;r<R;r++) {
                int row=warp_row+r;
                int wq[8]; float wds,wmdm;
                c_decode_q4_blk32(data[row*blocks+b_super],sb,wq,wds,wmdm);
                #pragma unroll
                for (int t=0;t<T;t++) {
                    int4 x0=sq0[t][lane],x1=sq1[t][lane];
                    float2 ds=sds[t][lane];
                    int dot=__dp4a(wq[0],x0.x,0);
                    dot=__dp4a(wq[1],x0.y,dot);
                    dot=__dp4a(wq[2],x0.z,dot);
                    dot=__dp4a(wq[3],x0.w,dot);
                    dot=__dp4a(wq[4],x1.x,dot);
                    dot=__dp4a(wq[5],x1.y,dot);
                    dot=__dp4a(wq[6],x1.z,dot);
                    dot=__dp4a(wq[7],x1.w,dot);
                    sum[r][t]=__fmaf_rn(wds*ds.x,float(dot),__fmaf_rn(-wmdm,ds.y,sum[r][t]));
                }
            }
            if (tile+1<n_tiles) __syncthreads();
        }
        #pragma unroll
        for (int r=0;r<R;r++) {
            int row=warp_row+r;
            #pragma unroll
            for (int t=0;t<T;t++) {
                for (int s=16;s;s>>=1) sum[r][t]+=__shfl_xor_sync(0xffffffff,sum[r][t],s);
                if (!lane) dst[(first+t)*rows+row]=sum[r][t];
            }
        }
    }
}

template<int T>
__global__ void c_router_wide(const float *__restrict__ w,const float *__restrict__ x,float *dst) {
    __shared__ float sx[T][256];
    int first=T*blockIdx.y;
    int row=blockIdx.x*2+(threadIdx.x>>5),lane=threadIdx.x&31;
    const float *wr=w+row*2048;
    float sum[T]{};
    #pragma unroll 1
    for (int base=0;base<2048;base+=256) {
        for (int idx=threadIdx.x;idx<T*256;idx+=64) {
            int t=idx>>8,c=idx&255;
            sx[t][c]=x[(first+t)*2048+base+c];
        }
        __syncthreads();
        #pragma unroll
        for (int k=0;k<8;k++) {
            int c=k*32+lane;
            float wv=wr[base+c];
            #pragma unroll
            for (int t=0;t<T;t++) sum[t]=__fmaf_rn(wv,sx[t][c],sum[t]);
        }
        if (base+256<2048) __syncthreads();
    }
    #pragma unroll
    for (int t=0;t<T;t++) {
        for (int s=16;s;s/=2) sum[t]+=__shfl_xor_sync(0xffffffff,sum[t],s);
        if (!lane) dst[(first+t)*128+row]=sum[t];
    }
}

template<int T>
void launch_child_dense(bool q3,bool q6,unsigned blocks,int rows,int W,const void *w,const Q8 *x,
                        float *dst,cudaStream_t stream) {
    if (q3) {
        child_dense_wide<T,8,Q3,1><<<dim3(rows/8,W/T),256,0,stream>>>(static_cast<const Q3 *>(w),x,dst,rows);
    } else if (q6) {
        child_dense_wide<T,8,Q6,4><<<dim3(rows/32,W/T),256,0,stream>>>(static_cast<const Q6 *>(w),x,dst,rows);
    } else if (blocks==16) {
        child_dense_wide<T,16,Q4,1><<<dim3(rows/4,W/T),128,0,stream>>>(static_cast<const Q4 *>(w),x,dst,rows);
    } else {
        child_dense_wide<T,8,Q4,1><<<dim3(rows/4,W/T),128,0,stream>>>(static_cast<const Q4 *>(w),x,dst,rows);
    }
}

void dispatch_child_dense(int type,int cols,int rows,int W,const void *w,const Q8 *x,float *dst,cudaStream_t stream) {
    bool q3=(type==GGML_TYPE_Q3_K),q6=(type==GGML_TYPE_Q6_K);
    unsigned blocks=cols/256;
    if (!(W%16) && !q6) launch_child_dense<16>(q3,q6,blocks,rows,W,w,x,dst,stream);
    else if (!(W%8)) launch_child_dense<8>(q3,q6,blocks,rows,W,w,x,dst,stream);
    else if (!(W%4)) launch_child_dense<4>(q3,q6,blocks,rows,W,w,x,dst,stream);
    else if (!(W%2)) launch_child_dense<2>(q3,q6,blocks,rows,W,w,x,dst,stream);
    else launch_child_dense<1>(q3,q6,blocks,rows,W,w,x,dst,stream);
}

void dispatch_child_router(int W,const float *w,const float *x,float *dst,cudaStream_t stream) {
    if (!(W%16)) c_router_wide<16><<<dim3(64,W/16),64,0,stream>>>(w,x,dst);
    else if (!(W%8)) c_router_wide<8><<<dim3(64,W/8),64,0,stream>>>(w,x,dst);
    else if (!(W%4)) c_router_wide<4><<<dim3(64,W/4),64,0,stream>>>(w,x,dst);
    else if (!(W%2)) c_router_wide<2><<<dim3(64,W/2),64,0,stream>>>(w,x,dst);
    else c_router_wide<1><<<dim3(64,W),64,0,stream>>>(w,x,dst);
}

__global__ void c_moe_index(const int *__restrict__ ids,int width,int id_stride,
                            int *__restrict__ counts,unsigned short *__restrict__ picks,
                            int *__restrict__ active) {
    __shared__ int s_ids[64*8];
    __shared__ int n_active;
    int total=width*8;
    for (int i=threadIdx.x;i<total;i+=128) s_ids[i]=ids[(i/8)*id_stride+(i%8)];
    if (!threadIdx.x) n_active=0;
    __syncthreads();
    int e=threadIdx.x,cnt=0;
    for (int i=0;i<total;i++) if (s_ids[i]==e) picks[e*64+cnt++]=static_cast<unsigned short>(i);
    counts[e]=cnt;
    if (cnt) {
        int slot=atomicAdd(&n_active,1);
        active[slot+1]=e;
    }
    __syncthreads();
    if (!threadIdx.x) active[0]=n_active;
}

// Fused RMSNorm + weight MUL (+ optional Q8_1 quant for 2048-dim attn_norm/result_norm).
// Replaces GGML_OP_RMS_NORM + GGML_OP_MUL (+ c_quant_q8_1) across all 48 layers.
template<bool WRITE_Q8>
__global__ void c_rms_norm_mul_2048(const float *__restrict__ x,const float *__restrict__ w,
                                    float *__restrict__ y,Q8 *__restrict__ q_out,float eps) {
    __shared__ float s_sum[8];
    int row=blockIdx.x,tid=threadIdx.x;
    const float *xr=x+size_t(row)*2048;
    float *yr=y+size_t(row)*2048;
    float vals[8],ss=0.0f;
    #pragma unroll
    for (int k=0;k<8;k++) {
        float v=xr[k*256+tid];
        vals[k]=v;
        ss=__fmaf_rn(v,v,ss);
    }
    #pragma unroll
    for (int d=16;d>0;d>>=1) ss+=__shfl_xor_sync(0xffffffff,ss,d);
    if ((tid&31)==0) s_sum[tid>>5]=ss;
    __syncthreads();
    if (tid<32) {
        float t=tid<8?s_sum[tid]:0.0f;
        #pragma unroll
        for (int d=4;d>0;d>>=1) t+=__shfl_xor_sync(0xffffffff,t,d);
        if (!tid) s_sum[0]=rsqrtf(t*(1.0f/2048.0f)+eps);
    }
    __syncthreads();
    float inv=s_sum[0];
    int warp=tid>>5,lane=tid&31;
    #pragma unroll
    for (int k=0;k<8;k++) {
        int col=k*256+tid;
        float out_v=vals[k]*inv*w[col];
        yr[col]=out_v;
        if constexpr (WRITE_Q8) {
            float amax=fabsf(out_v),sum=out_v;
            #pragma unroll
            for (int d=16;d>0;d>>=1) {
                amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,d));
                sum+=__shfl_xor_sync(0xffffffff,sum,d);
            }
            float d=amax/127.0f;
            signed char q=amax==0.0f?0:static_cast<signed char>(roundf(out_v/d));
            int ib=row*64+k*8+warp;
            reinterpret_cast<signed char *>(q_out[ib].q)[lane]=q;
            if (!lane) { q_out[ib].d=__float2half(d); q_out[ib].sum=__float2half(sum); }
        }
    }
}

__global__ void c_rms_norm_mul_128(const float *__restrict__ x,const float *__restrict__ w,
                                   float *__restrict__ y,float eps) {
    __shared__ float s_sum[4];
    int row=blockIdx.x,d=threadIdx.x;
    float v=x[size_t(row)*128+d];
    float ss=v*v;
    #pragma unroll
    for (int s=16;s>0;s>>=1) ss+=__shfl_xor_sync(0xffffffff,ss,s);
    if ((d&31)==0) s_sum[d>>5]=ss;
    __syncthreads();
    float inv=rsqrtf((s_sum[0]+s_sum[1]+s_sum[2]+s_sum[3])*(1.0f/128.0f)+eps);
    y[size_t(row)*128+d]=v*inv*w[d];
}

__global__ void c_quant_q8_1(const float *__restrict__ src,Q8 *__restrict__ dst,int cols) {
    int row=blockIdx.y;
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=cols) return;
    float xi=src[row*cols+col];
    float amax=fabsf(xi),sum=xi;
    #pragma unroll
    for (int s=16;s>0;s>>=1) {
        amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,s,32));
        sum+=__shfl_xor_sync(0xffffffff,sum,s,32);
    }
    float d=amax/127.0f;
    signed char q=amax==0.0f?0:static_cast<signed char>(roundf(xi/d));
    int ib=row*(cols/32)+col/32,iqs=col%32;
    reinterpret_cast<signed char *>(dst[ib].q)[iqs]=q;
    if (!iqs) { dst[ib].d=__float2half(d); dst[ib].sum=__float2half(sum); }
}

template<int M>
__global__ void c_fused_gate_up_320(const Q3 *__restrict__ up,const Q3 *__restrict__ gate,
                                    const Q8 *__restrict__ input,const int *__restrict__ counts,
                                    const unsigned short *__restrict__ picks,const int *__restrict__ active,
                                    float *__restrict__ glu_out) {
    int slot=blockIdx.y;
    if (slot>=active[0]) return;
    int e=active[slot+1],cnt=counts[e];
    int row=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31,col=lane&15;
    auto wu=up+(e*320+row)*8,wg=gate+(e*320+row)*8;
    __shared__ int4 sw[M][128];
    __shared__ float4 sd[M][16];
    __shared__ unsigned short sp[M];
    for (int base=0;base<cnt;base+=M) {
        int n=cnt-base<M?cnt-base:M;
        if (threadIdx.x<n) sp[threadIdx.x]=picks[e*64+base+threadIdx.x];
        __syncthreads();
        for (int idx=threadIdx.x;idx<n*128;idx+=128) {
            int t=idx>>7,p=idx&127,b0=4*(p>>3),q=p&7;
            auto *x=input+(int(sp[t])>>3)*64+b0;
            sw[t][p]=make_int4(x[0].q[q],x[1].q[q],x[2].q[q],x[3].q[q]);
            if (!q) sd[t][p>>3]=make_float4(__half2float(x[0].d),__half2float(x[1].d),
                                            __half2float(x[2].d),__half2float(x[3].d));
        }
        __syncthreads();
        float u[M]{},g[M]{};
        #pragma unroll 1
        for (int j=0;j<4;j++) {
            int p=32*j+lane,b=2*j+(lane>>4),di=p>>3;
            int wq[4],ws[4]; float wd;
            c_decode_q3(wu[b],col,wq,ws,wd);
            float fws0=float(ws[0]),fws1=float(ws[1]),fws2=float(ws[2]),fws3=float(ws[3]);
            #pragma unroll
            for (int t=0;t<M;t++) if (t<n) {
                int4 xv=sw[t][p];
                float4 dv=sd[t][di];
                float acc=__fmaf_rn(dv.x,fws0*float(__dp4a(wq[0],xv.x,0)),0.0f);
                acc=__fmaf_rn(dv.y,fws1*float(__dp4a(wq[1],xv.y,0)),acc);
                acc=__fmaf_rn(dv.z,fws2*float(__dp4a(wq[2],xv.z,0)),acc);
                acc=__fmaf_rn(dv.w,fws3*float(__dp4a(wq[3],xv.w,0)),acc);
                u[t]=__fadd_rn(u[t],__fmul_rn(wd,acc));
            }
            c_decode_q3(wg[b],col,wq,ws,wd);
            fws0=float(ws[0]); fws1=float(ws[1]); fws2=float(ws[2]); fws3=float(ws[3]);
            #pragma unroll
            for (int t=0;t<M;t++) if (t<n) {
                int4 xv=sw[t][p];
                float4 dv=sd[t][di];
                float acc=__fmaf_rn(dv.x,fws0*float(__dp4a(wq[0],xv.x,0)),0.0f);
                acc=__fmaf_rn(dv.y,fws1*float(__dp4a(wq[1],xv.y,0)),acc);
                acc=__fmaf_rn(dv.z,fws2*float(__dp4a(wq[2],xv.z,0)),acc);
                acc=__fmaf_rn(dv.w,fws3*float(__dp4a(wq[3],xv.w,0)),acc);
                g[t]=__fadd_rn(g[t],__fmul_rn(wd,acc));
            }
        }
        #pragma unroll
        for (int t=0;t<M;t++) if (t<n) {
            for (int s=16;s;s>>=1) {
                u[t]+=__shfl_xor_sync(0xffffffff,u[t],s);
                g[t]+=__shfl_xor_sync(0xffffffff,g[t],s);
            }
            if (!lane) glu_out[int(sp[t])*320+row]=u[t]*(g[t]/(1.0f+expf(-g[t])));
        }
        if (base+M<cnt) __syncthreads();
    }
}

template<int M>
__global__ void c_fused_down_q5_1(const Q5_1 *__restrict__ banks,const Q8 *__restrict__ input,
                                  const int *__restrict__ counts,const unsigned short *__restrict__ picks,
                                  const int *__restrict__ active,float *__restrict__ out) {
    int slot=blockIdx.y;
    if (slot>=active[0]) return;
    int e=active[slot+1],cnt=counts[e];
    int row=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x%8;
    const Q5_1 *w=banks+(e*2048+row)*10;
    __shared__ int sq[M][10][8];
    __shared__ float sd[M][10],ss[M][10];
    __shared__ unsigned short sp[M];
    for (int base=0;base<cnt;base+=M) {
        int n=cnt-base<M?cnt-base:M;
        if (threadIdx.x<n) sp[threadIdx.x]=picks[e*64+base+threadIdx.x];
        __syncthreads();
        for (int idx=threadIdx.x;idx<n*80;idx+=128) {
            int t=idx/80,rem=idx%80,b=rem/8,q=rem%8;
            auto &v=input[int(sp[t])*10+b];
            sq[t][b][q]=v.q[q];
            if (!q) { sd[t][b]=__half2float(v.d); ss[t][b]=__half2float(v.sum); }
        }
        __syncthreads();
        float acc[M]{};
        #pragma unroll
        for (int k=0;k<2;k++) {
            int b=lane+8*k;
            if (b<10) {
                const Q5_1 &wb=w[b];
                unsigned qh=wb.qh;
                int vi0[4],vi1[4];
                #pragma unroll
                for (int i=0;i<4;i++) {
                    unsigned vl=wb.qs[i],vh=qh>>(4*i);
                    vi0[i]=(vl&0x0F0F0F0Fu)|((vh<<4)&0x00000010u)|((vh<<11)&0x00001000u)|
                           ((vh<<18)&0x00100000u)|((vh<<25)&0x10000000u);
                    vi1[i]=((vl>>4)&0x0F0F0F0Fu)|((vh>>12)&0x00000010u)|((vh>>5)&0x00001000u)|
                           ((vh<<2)&0x00100000u)|((vh<<9)&0x10000000u);
                }
                float2 dmf=__half22float2(wb.dm);
                #pragma unroll
                for (int t=0;t<M;t++) if (t<n) {
                    int sumi=0;
                    #pragma unroll
                    for (int i=0;i<4;i++) {
                        sumi=__dp4a(vi0[i],sq[t][b][i],sumi);
                        sumi=__dp4a(vi1[i],sq[t][b][i+4],sumi);
                    }
                    acc[t]+=sumi*(dmf.x*sd[t][b])+dmf.y*ss[t][b];
                }
            }
        }
        #pragma unroll
        for (int t=0;t<M;t++) if (t<n) {
            for (int s=4;s;s>>=1) acc[t]+=__shfl_xor_sync(0xffffffff,acc[t],s,8);
            if (!lane) out[int(sp[t])*2048+row]=acc[t];
        }
        if (base+M<cnt) __syncthreads();
    }
}

template<int M>
__global__ void c_fused_down_q8_0(const Q8_0 *__restrict__ banks,const Q8 *__restrict__ input,
                                  const int *__restrict__ counts,const unsigned short *__restrict__ picks,
                                  const int *__restrict__ active,float *__restrict__ out) {
    int slot=blockIdx.y;
    if (slot>=active[0]) return;
    int e=active[slot+1],cnt=counts[e];
    int row=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x%8;
    const Q8_0 *w=banks+(e*2048+row)*10;
    __shared__ int sq[M][10][8];
    __shared__ float sd[M][10];
    __shared__ unsigned short sp[M];
    for (int base=0;base<cnt;base+=M) {
        int n=cnt-base<M?cnt-base:M;
        if (threadIdx.x<n) sp[threadIdx.x]=picks[e*64+base+threadIdx.x];
        __syncthreads();
        for (int idx=threadIdx.x;idx<n*80;idx+=128) {
            int t=idx/80,rem=idx%80,b=rem/8,q=rem%8;
            auto &v=input[int(sp[t])*10+b];
            sq[t][b][q]=v.q[q];
            if (!q) sd[t][b]=__half2float(v.d);
        }
        __syncthreads();
        float acc[M]{};
        #pragma unroll
        for (int k=0;k<2;k++) {
            int b=lane+8*k;
            if (b<10) {
                const Q8_0 &wb=w[b];
                int wv[8];
                #pragma unroll
                for (int i=0;i<8;i++) wv[i]=int(pair(wb.qs,i));
                float wd=__half2float(wb.d);
                #pragma unroll
                for (int t=0;t<M;t++) if (t<n) {
                    int sumi=0;
                    #pragma unroll
                    for (int i=0;i<8;i++) sumi=__dp4a(wv[i],sq[t][b][i],sumi);
                    acc[t]+=sumi*(wd*sd[t][b]);
                }
            }
        }
        #pragma unroll
        for (int t=0;t<M;t++) if (t<n) {
            for (int s=4;s;s>>=1) acc[t]+=__shfl_xor_sync(0xffffffff,acc[t],s,8);
            if (!lane) out[int(sp[t])*2048+row]=acc[t];
        }
        if (base+M<cnt) __syncthreads();
    }
}

struct ChildFusedScratch {
    Q8 *q_in=nullptr,*q_mid=nullptr;
    int *counts=nullptr,*active=nullptr;
    unsigned short *picks=nullptr;
};
ChildFusedScratch cf_scratch{};
int c_score_width=0;
int *c_score_choices=nullptr;
#endif
#ifdef MICRO_CHILD_DFLASH
dflash::DFlashEngine g_dflash;
bool g_dflash_ready=false;
int g_dflash_capture=0;
inline int dflash_layer_slot(const char *name) {
    if (!name || name[0]!='l' || name[1]!='_' || name[2]!='o') return -1;
    if (!std::strcmp(name,"l_out-0")) return 0;
    if (!std::strcmp(name,"l_out-11")) return 1;
    if (!std::strcmp(name,"l_out-22")) return 2;
    if (!std::strcmp(name,"l_out-33")) return 3;
    if (!std::strcmp(name,"l_out-44")) return 4;
    return -1;
}
#endif

struct Fusion { const void *bias; const Q3 *gate; const void *gate_bias; ggml_glu_op op; };
template<class T> T arg(void *p) { T x; memcpy(&x,p,sizeof(x)); return x; }

constexpr char sym_q3_glu[]="_Z13mul_mat_vec_qIL9ggml_type11ELi1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char sym_q3[]    ="_Z13mul_mat_vec_qIL9ggml_type11ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char sym_q4[]    ="_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char sym_q4_b[]  ="_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char sym_q5_1[]  ="_Z13mul_mat_vec_qIL9ggml_type7ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char sym_q8_0[]  ="_Z13mul_mat_vec_qIL9ggml_type8ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char sym_q6[]    ="_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";

long long intercepted[9]{};
thread_local cudaStream_t cur_stream=nullptr;

// Single-segment CUDA Graph state for 48-layer decode.
cudaStream_t g_stream=nullptr;
cudaGraphExec_t g_instance=nullptr;
std::vector<GraphNode> g_layout;
long long g_eager=0,g_captured=0,g_replayed=0;
#ifdef MICRO_CHILD_WIDTH
struct WidthGraphSlot {
    cudaStream_t stream=nullptr;
    cudaGraphExec_t exec=nullptr;
    std::vector<GraphNode> layout;
    int width=0;
    bool capture_flag=false;
};
WidthGraphSlot wg_slots[3]{}; // 0: W=1, 1: W=4, 2: W=8
#endif

// GPU greedy state.
Pick *d_pick=nullptr;
int *h_pick_id=nullptr;
int picked_token=-1;

bool env_on(const char *name,bool def) {
    const char *v=std::getenv(name);
    if (!v) return def;
    return std::strcmp(v,"0")!=0;
}
}

extern "C" int child_fast_token() {
    int id=picked_token;
    picked_token=-1;
    return id;
}

#ifdef MICRO_CHILD_WIDTH
extern "C" void child_width_score(int *choices,int width) {
    c_score_choices=choices;
    c_score_width=width;
}
#endif
#ifdef MICRO_CHILD_DFLASH
extern "C" void child_dflash_init(const char *q4_path,const char *st_path) {
    g_dflash.load(q4_path,st_path);
    g_dflash_ready=true;
}
extern "C" void child_dflash_reset() {
    if (g_dflash_ready) g_dflash.reset();
}
extern "C" void child_dflash_capture(int n) {
    g_dflash_capture=n;
}
extern "C" void child_dflash_ingest(int n_accepted) {
    if (g_dflash_ready && n_accepted>0) g_dflash.ingest_context(n_accepted,cur_stream);
}
extern "C" void child_dflash_ingest_range(int row_off,int n_accepted) {
    if (g_dflash_ready && n_accepted>0) g_dflash.ingest_context_range(row_off,n_accepted,cur_stream);
}
extern "C" void child_dflash_propose(int anchor_id,int *top1,int *top2,float *gaps) {
    dflash::Top3Out out{};
    g_dflash.propose(anchor_id,out,cur_stream);
    std::memcpy(top1,out.top1,sizeof(out.top1));
    std::memcpy(top2,out.top2,sizeof(out.top2));
    std::memcpy(gaps,out.gap,sizeof(out.gap));
}
extern "C" void child_dflash_propose3(int anchor_id,int *top1,int *top2,int *top3,float *gaps,float *gaps2) {
    dflash::Top3Out out{};
    g_dflash.propose(anchor_id,out,cur_stream);
    std::memcpy(top1,out.top1,sizeof(out.top1));
    std::memcpy(top2,out.top2,sizeof(out.top2));
    std::memcpy(top3,out.top3,sizeof(out.top3));
    std::memcpy(gaps,out.gap,sizeof(out.gap));
    std::memcpy(gaps2,out.gap2,sizeof(out.gap2));
}
extern "C" int child_dflash_in_vocab(int token_id) {
    if (!g_dflash_ready || token_id<0 || token_id>=dflash::TARGET_VOCAB) return 0;
    return g_dflash.h_t2d[token_id];
}
int g_kv_shift_src=0,g_kv_shift_dst=0,g_kv_shift_cnt=0;
void **d_kv_ptrs=nullptr;
void *h_kv_ptrs[96]{};
int n_kv_ptrs_cached=0;
long long g_kv_shifts=0;

__global__ void c_kv_shift_rows(void *const *__restrict__ ptrs,int src_base,int dst_base,int count) {
    auto *base=static_cast<uint4 *>(ptrs[blockIdx.x]);
    int tid=threadIdx.x;
    for (int c=0;c<count;c++) {
        base[(dst_base+c)*64+tid]=base[(src_base+c)*64+tid];
    }
}

extern "C" void child_dflash_kv_shift(int src_base,int dst_base,int count) {
    g_kv_shift_src=src_base;
    g_kv_shift_dst=dst_base;
    g_kv_shift_cnt=count;
}
#endif

extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t stream) {
    using Launch=cudaError_t (*)(const void *,dim3,dim3,void **,size_t,cudaStream_t);
    static auto launch=reinterpret_cast<Launch>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    cur_stream=stream;
#ifdef MICRO_CHILD_WIDTH
    static bool no_dense=env_on("CW_NO_DENSE",false);
    static bool no_w1=env_on("CW_NO_W1",false);
    if (!no_dense && c_score_width>=4 && grid.z==unsigned(c_score_width) && grid.y==1 &&
        block.x==32 && block.y==4 && block.z==1 && !sm) {
        const char *name=nullptr;
        if (cudaFuncGetName(&name,fn)==cudaSuccess && name) {
            bool q3=!strcmp(name,sym_q3),q4=!strcmp(name,sym_q4),q6=!strcmp(name,sym_q6);
            if (q3 || q4 || q6) {
                auto w=arg<const void *>(args[0]);
                auto x=arg<const Q8 *>(args[1]);
                auto dst=arg<float *>(args[4]);
                unsigned blocks=grid.x==2048?16:8;
                if (w && x && dst && !arg<const int *>(args[2]) && !(grid.z%4) &&
                    ((q3 && (grid.x==4096 || grid.x==512)) || (q4 && (grid.x==512 || grid.x==2048)) ||
                     (q6 && grid.x==151936))) {
                    if (!(grid.z%16)) launch_child_dense<16>(q3,q6,blocks,grid.x,grid.z,w,x,dst,stream);
                    else if (!(grid.z%8)) launch_child_dense<8>(q3,q6,blocks,grid.x,grid.z,w,x,dst,stream);
                    else launch_child_dense<4>(q3,q6,blocks,grid.x,grid.z,w,x,dst,stream);
                    intercepted[2]++;
                    return cudaGetLastError();
                }
            }
        }
    }
#endif
    if (no_w1 || grid.z!=1 || block.x!=32 || block.y!=4 || block.z!=1 || sm)
        return launch(fn,grid,block,args,sm,stream);
    bool is_gate=(grid.y==8 && grid.x==320);
    bool is_down=(grid.y==8 && grid.x==2048);
    bool is_dense=(grid.y==1 && (grid.x==4096 || grid.x==512 || grid.x==2048 || grid.x==151936));
    if (!is_gate && !is_down && !is_dense) return launch(fn,grid,block,args,sm,stream);

    static const void *known[7]{};
    int kind=-1;
    for (int k=0;k<7;k++) if (fn==known[k]) { kind=k; break; }
    if (kind<0) {
        const char *name=nullptr;
        if (cudaFuncGetName(&name,fn)!=cudaSuccess || !name) return launch(fn,grid,block,args,sm,stream);
        if (!strcmp(name,sym_q3_glu)) kind=0;
        else if (!strcmp(name,sym_q5_1)) kind=1;
        else if (!strcmp(name,sym_q3)) kind=2;
        else if (!strcmp(name,sym_q4)) kind=3;
        else if (!strcmp(name,sym_q4_b)) kind=4;
        else if (!strcmp(name,sym_q6)) kind=5;
        else if (!strcmp(name,sym_q8_0)) kind=6;
        else return launch(fn,grid,block,args,sm,stream);
        known[kind]=fn;
    }

    auto w=arg<const void *>(args[0]);
    auto x=arg<const Q8 *>(args[1]);
    auto ids=arg<const int *>(args[2]);
    auto f=arg<Fusion>(args[3]);
    auto dst=arg<float *>(args[4]);

    if (kind==0 && is_gate && ids && f.gate && f.op==GGML_GLU_OP_SWIGLU) {
        child_q3_kernel<4,true,320><<<dim3(80,8),128,0,stream>>>(
            static_cast<const Q3 *>(w),f.gate,x,ids,dst);
        intercepted[0]++;
        return cudaGetLastError();
    }
    if ((kind==1 || kind==6) && is_down && ids && arg<unsigned>(args[5])==320) {
        unsigned stride_x=arg<unsigned>(args[12]);
        if (kind==6) {
            child_down_q8_0<<<dim3(128,8),128,0,stream>>>(
                static_cast<const Q8_0 *>(w),x,ids,stride_x,dst);
            intercepted[8]++;
        } else {
            child_down_q5_1<<<dim3(128,8),128,0,stream>>>(
                static_cast<const Q5_1 *>(w),x,ids,stride_x,dst);
            intercepted[1]++;
        }
        return cudaGetLastError();
    }
    if (is_dense && !ids) {
        auto bias=static_cast<const float *>(f.bias);
        if (kind==2 && (grid.x==4096 || grid.x==512) && !bias) {
            child_q3_kernel<8,false,0><<<grid.x/8,256,0,stream>>>(
                static_cast<const Q3 *>(w),nullptr,x,nullptr,dst);
            intercepted[2]++;
            return cudaGetLastError();
        }
        if ((kind==3 || kind==4) && grid.x==2048 && arg<unsigned>(args[5])==4096) {
            child_staged_dense<16,4><<<grid.x/4,128,0,stream>>>(
                static_cast<const Q4 *>(w),x,bias,dst);
            intercepted[3]++;
            return cudaGetLastError();
        }
        if (kind==3 && grid.x==512 && arg<unsigned>(args[5])==2048 && !bias) {
            child_staged_dense<8,4><<<grid.x/4,128,0,stream>>>(
                static_cast<const Q4 *>(w),x,nullptr,dst);
            intercepted[4]++;
            return cudaGetLastError();
        }
        if (kind==5 && grid.x==151936 && arg<unsigned>(args[5])==2048 && !bias) {
            child_staged_dense<8,8><<<grid.x/8,256,0,stream>>>(
                static_cast<const Q6 *>(w),x,nullptr,dst);
            intercepted[5]++;
            return cudaGetLastError();
        }
    }
    return launch(fn,grid,block,args,sm,stream);
}

static ggml_status run_merged(ggml_backend_t backend,ggml_cgraph *g,
                              decltype(&ggml_backend_graph_compute_async) original) {
    static bool do_merge=env_on("CHILD_MERGE",true);
    if (!do_merge) return original(backend,g);
    auto **v=ggml_graph_nodes(g);
    int n=ggml_graph_n_nodes(g),begin=0;
    for (int i=0;i+15<n;i++) {
        if (v[i]->op!=GGML_OP_MUL) continue;
        auto *dn=v[i]->src[0],*wt=v[i]->src[1];
        if (!dn || !wt || dn->type!=GGML_TYPE_F32 || dn->ne[0]!=2048 || dn->ne[1]!=8 || dn->ne[2]!=1 ||
            !ggml_is_contiguous(dn) || wt->type!=GGML_TYPE_F32 || ggml_nelements(wt)!=8 || !ggml_is_contiguous(wt))
            continue;
        bool ok=true;
        for (int j=0;j<8 && ok;j++) {
            auto *vw=v[i+1+j];
            if (vw->op!=GGML_OP_VIEW || vw->src[0]!=v[i] || vw->view_offs!=size_t(j)*2048*sizeof(float) ||
                (j && (v[i+8+j]->op!=GGML_OP_ADD || v[i+8+j]->src[1]!=vw || v[i+8+j]->src[0]!=v[i+(j==1?1:7+j)])))
                ok=false;
        }
        if (!ok) continue;
        auto *out=v[i+15];
        if (out->type!=GGML_TYPE_F32 || !ggml_is_contiguous(out) || out->ne[0]!=2048 || ggml_nelements(out)!=2048)
            continue;
        const float *res_ptr=nullptr;
        int end_idx=i+15;
        if (i+16<n && v[i+16]->op==GGML_OP_ADD && (v[i+16]->src[0]==out || v[i+16]->src[1]==out)) {
            auto *add=v[i+16];
            auto *other=(add->src[0]==out)?add->src[1]:add->src[0];
            if (other && other->type==GGML_TYPE_F32 && ggml_is_contiguous(other) && ggml_nelements(other)==2048 &&
                add->type==GGML_TYPE_F32 && ggml_is_contiguous(add) && ggml_nelements(add)==2048) {
                res_ptr=static_cast<const float *>(other->data);
                out=add;
                end_idx=i+16;
            }
        }
        if (begin<i) {
            auto prefix=ggml_graph_view(g,begin,i);
            auto rc=original(backend,&prefix);
            if (rc!=GGML_STATUS_SUCCESS) return rc;
        }
        child_weighted_sum<<<8,256,0,cur_stream>>>(
            static_cast<const float *>(dn->data),static_cast<const float *>(wt->data),
            res_ptr,static_cast<float *>(out->data));
        check(cudaGetLastError());
        intercepted[6]++;
        i=end_idx;
        begin=i+1;
    }
    if (!begin) return original(backend,g);
    if (begin<n) {
        auto suffix=ggml_graph_view(g,begin,n);
        return original(backend,&suffix);
    }
    return GGML_STATUS_SUCCESS;
}

extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend,ggml_cgraph *g) {
    static auto original=reinterpret_cast<decltype(&ggml_backend_graph_compute_async)>(
        dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async"));
    static bool do_graph=env_on("CHILD_GRAPH",true);
    if (std::strcmp(ggml_backend_name(backend),"CUDA0")) return original(backend,g);
    int n=ggml_graph_n_nodes(g);
    auto **v=ggml_graph_nodes(g);
#ifdef MICRO_CHILD_WIDTH
    static bool no_moe=env_on("CW_NO_MOE",false);
    static bool no_wmerge=env_on("CW_NO_MERGE",false);
    static bool no_dense=env_on("CW_NO_DENSE",false);
#ifdef MICRO_CHILD_DFLASH
    static bool fuse_w1=env_on("CW_FUSE_W1",true);
#else
    static bool fuse_w1=env_on("CW_FUSE_W1",false);
#endif
    static bool do_prof=env_on("CW_PROF",false);
#ifdef MICRO_CHILD_DFLASH
    if (g_kv_shift_cnt>0) {
        int src=g_kv_shift_src,dst=g_kv_shift_dst,cnt=g_kv_shift_cnt;
        g_kv_shift_cnt=0;
        void *cur_ptrs[96];
        int np=0;
        for (int i=0;i<n && np<96;i++) {
            if (v[i]->op==GGML_OP_SET_ROWS && v[i]->type==GGML_TYPE_F16 &&
                v[i]->ne[0]==512 && v[i]->nb[1]==1024 && v[i]->data) {
                cur_ptrs[np++]=v[i]->data;
            }
        }
        if (np!=96) {
            std::fprintf(stderr,"KV shift expected 96 F16 SET_ROWS tensors, got %d\n",np);
            std::_Exit(EXIT_FAILURE);
        }
        if (!d_kv_ptrs) check(cudaMalloc(&d_kv_ptrs,96*sizeof(void *)));
        if (n_kv_ptrs_cached!=96 || std::memcmp(h_kv_ptrs,cur_ptrs,sizeof(cur_ptrs))) {
            std::memcpy(h_kv_ptrs,cur_ptrs,sizeof(cur_ptrs));
            check(cudaMemcpyAsync(d_kv_ptrs,h_kv_ptrs,sizeof(cur_ptrs),cudaMemcpyHostToDevice,cur_stream));
            n_kv_ptrs_cached=96;
        }
        c_kv_shift_rows<<<96,64,0,cur_stream>>>(d_kv_ptrs,src,dst,cnt);
        check(cudaGetLastError());
        g_kv_shifts++;
        return GGML_STATUS_SUCCESS;
    }
    // Prefill hidden-state capture for DFlash (runs when c_score_width == 0 and g_dflash_capture > 0)
    if (g_dflash_ready && g_dflash_capture>0 && c_score_width==0 && n>500) {
        int begin=0;
        int m_tok=0;
        for (int i=0;i<n;i++) {
            int slot=dflash_layer_slot(v[i]->name);
            if (slot>=0) {
                auto part=ggml_graph_view(g,begin,i+1);
                auto rc=original(backend,&part);
                if (rc!=GGML_STATUS_SUCCESS) return rc;
                m_tok=int(ggml_nrows(v[i]));
                check(cudaMemcpyAsync(g_dflash.d_hs[slot],v[i]->data,
                                      size_t(m_tok)*dflash::D_MODEL*sizeof(float),
                                      cudaMemcpyDeviceToDevice,cur_stream));
                begin=i+1;
            }
        }
        if (begin<n) {
            auto suffix=ggml_graph_view(g,begin,n);
            auto rc=original(backend,&suffix);
            if (rc!=GGML_STATUS_SUCCESS) return rc;
        }
        if (m_tok>0) g_dflash.ingest_context(m_tok,cur_stream);
        return GGML_STATUS_SUCCESS;
    }
#endif
    if ((c_score_width>=2 || (fuse_w1 && c_score_width==1)) && n>500) {
        int W=c_score_width;
        if (!cf_scratch.q_in) {
            check(cudaMalloc(&cf_scratch.q_in,64*128*sizeof(Q8)));
            check(cudaMalloc(&cf_scratch.q_mid,64*8*10*sizeof(Q8)));
            check(cudaMalloc(&cf_scratch.counts,128*sizeof(int)));
            check(cudaMalloc(&cf_scratch.active,129*sizeof(int)));
            check(cudaMalloc(&cf_scratch.picks,128*64*sizeof(unsigned short)));
        }
        auto exec_width=[&]() -> ggml_status {
        static float prof_ms[12]{}; // 0=other,1=Q,2=gate,3=down,4=wsum,5=K,6=V,7=O,8=router,9=vocab,10=fallback
        static int prof_calls=0,prof_w=0;
        static cudaEvent_t ev0=nullptr,ev1=nullptr;
        if (do_prof && !ev0) { check(cudaEventCreate(&ev0)); check(cudaEventCreate(&ev1)); }
        if (do_prof && prof_w!=W) { for (int b=0;b<12;b++) prof_ms[b]=0; prof_calls=0; prof_w=W; }
        auto tick=[&](int bucket,auto &&fn_call) {
            if (!do_prof) { fn_call(); return; }
            cudaStream_t st=cur_stream;
            check(cudaEventRecord(ev0,st));
            fn_call();
            check(cudaEventRecord(ev1,cur_stream));
            check(cudaEventSynchronize(ev1));
            float ms=0; check(cudaEventElapsedTime(&ms,ev0,ev1));
            prof_ms[bucket]+=ms;
        };
        const void *q_cached_src=nullptr;
        int q_cached_cols=0;
        int begin=0;
        auto flush_prefix=[&](int end) -> ggml_status {
            if (begin>=end) return GGML_STATUS_SUCCESS;
            for (int k=begin;k<end;k++) if (v[k]->data==q_cached_src) { q_cached_src=nullptr; break; }
            ggml_status rc=GGML_STATUS_SUCCESS;
            tick(0,[&]{ auto prefix=ggml_graph_view(g,begin,end); rc=original(backend,&prefix); });
            return rc;
        };
        for (int i=0;i<n;i++) {
            auto *op=v[i];
            // 0. Fused RMSNorm + weight MUL (+ Q8 quant for 2048-dim attn_norm/result_norm)
            if (i+1<n && op->op==GGML_OP_RMS_NORM && v[i+1]->op==GGML_OP_MUL) {
                auto *mul=v[i+1];
                auto *x=op->src[0];
                auto *w=(mul->src[0]==op)?mul->src[1]:(mul->src[1]==op?mul->src[0]:nullptr);
                if (x && w && x->type==GGML_TYPE_F32 && w->type==GGML_TYPE_F32 && mul->type==GGML_TYPE_F32 &&
                    ggml_is_contiguous(x) && ggml_is_contiguous(w) && ggml_is_contiguous(mul) &&
                    x->ne[0]==w->ne[0] && ggml_nelements(w)==x->ne[0] &&
                    ggml_nelements(x)==ggml_nelements(mul) && (x->ne[0]==2048 || x->ne[0]==128)) {
                    if (begin<i) {
                        auto rc=flush_prefix(i);
                        if (rc!=GGML_STATUS_SUCCESS) return rc;
                    }
                    float eps=1e-6f;
                    std::memcpy(&eps,op->op_params,sizeof(float));
                    int nrows=int(ggml_nelements(x)/x->ne[0]);
                    bool write_q8=(x->ne[0]==2048 && nrows==W &&
                                   (!std::strncmp(mul->name,"attn_norm-",10) || !std::strcmp(mul->name,"result_norm")));
                    tick(0,[&]{
                        if (x->ne[0]==2048) {
                            if (write_q8) {
                                c_rms_norm_mul_2048<true><<<nrows,256,0,cur_stream>>>(
                                    static_cast<const float *>(x->data),static_cast<const float *>(w->data),
                                    static_cast<float *>(mul->data),cf_scratch.q_in,eps);
                            } else {
                                c_rms_norm_mul_2048<false><<<nrows,256,0,cur_stream>>>(
                                    static_cast<const float *>(x->data),static_cast<const float *>(w->data),
                                    static_cast<float *>(mul->data),nullptr,eps);
                            }
                        } else {
                            c_rms_norm_mul_128<<<nrows,128,0,cur_stream>>>(
                                static_cast<const float *>(x->data),static_cast<const float *>(w->data),
                                static_cast<float *>(mul->data),eps);
                        }
                    });
                    if (write_q8) { q_cached_src=mul->data; q_cached_cols=2048; }
                    else if (mul->data==q_cached_src) q_cached_src=nullptr;
                    check(cudaGetLastError());
                    i++;
                    begin=i+1;
                    continue;
                }
            }
            // 1. Cross-width fused GPU MoE block: (up/gate, gate/up, swiglu, down)
            if (i+3<n && op->op==GGML_OP_MUL_MAT_ID && v[i+1]->op==GGML_OP_MUL_MAT_ID &&
                v[i+2]->op==GGML_OP_GLU && ggml_get_glu_op(v[i+2])==GGML_GLU_OP_SWIGLU &&
                v[i+3]->op==GGML_OP_MUL_MAT_ID) {
                auto *glu=v[i+2],*dn=v[i+3];
                auto *gate=glu->src[0],*up=glu->src[1];
                bool is_q5=(dn->src[0]->type==GGML_TYPE_Q5_1),is_q8=(dn->src[0]->type==GGML_TYPE_Q8_0);
                if (!no_moe && ((gate==op && up==v[i+1]) || (up==op && gate==v[i+1])) &&
                    up->src[0]->type==GGML_TYPE_Q3_K && gate->src[0]->type==GGML_TYPE_Q3_K &&
                    (is_q5 || is_q8) && up->src[1]==gate->src[1] &&
                    up->src[2]==gate->src[2] && up->src[2]==dn->src[2] && dn->src[1]==glu &&
                    up->src[1]->ne[0]==2048 && up->src[1]->ne[2]==W &&
                    glu->ne[0]==320 && glu->ne[1]==8 && glu->ne[2]==W &&
                    dn->ne[0]==2048 && dn->ne[1]==8 && dn->ne[2]==W) {
                    if (begin<i) {
                        auto rc=flush_prefix(i);
                        if (rc!=GGML_STATUS_SUCCESS) return rc;
                    }
                    cudaStream_t st=cur_stream;
                    int max_active=W*8<128?W*8:128;
                    q_cached_src=nullptr;
                    tick(2,[&]{
                        c_moe_index<<<1,128,0,st>>>(static_cast<const int *>(up->src[2]->data),W,
                                                    int(up->src[2]->nb[1]/4),cf_scratch.counts,
                                                    cf_scratch.picks,cf_scratch.active);
                        c_quant_q8_1<<<dim3(8,W),256,0,st>>>(static_cast<const float *>(up->src[1]->data),
                                                             cf_scratch.q_in,2048);
                        if (W<=16) {
                            c_fused_gate_up_320<4><<<dim3(80,max_active),128,0,st>>>(
                                static_cast<const Q3 *>(up->src[0]->data),static_cast<const Q3 *>(gate->src[0]->data),
                                cf_scratch.q_in,cf_scratch.counts,cf_scratch.picks,cf_scratch.active,
                                static_cast<float *>(glu->data));
                        } else {
                            c_fused_gate_up_320<8><<<dim3(80,max_active),128,0,st>>>(
                                static_cast<const Q3 *>(up->src[0]->data),static_cast<const Q3 *>(gate->src[0]->data),
                                cf_scratch.q_in,cf_scratch.counts,cf_scratch.picks,cf_scratch.active,
                                static_cast<float *>(glu->data));
                        }
                    });
                    tick(3,[&]{
                        c_quant_q8_1<<<dim3(1,W*8),320,0,st>>>(static_cast<const float *>(glu->data),
                                                               cf_scratch.q_mid,320);
                        if (is_q8) {
                            if (W<=8)
                                c_fused_down_q8_0<4><<<dim3(128,max_active),128,0,st>>>(
                                    static_cast<const Q8_0 *>(dn->src[0]->data),cf_scratch.q_mid,
                                    cf_scratch.counts,cf_scratch.picks,cf_scratch.active,static_cast<float *>(dn->data));
                            else
                                c_fused_down_q8_0<8><<<dim3(128,max_active),128,0,st>>>(
                                    static_cast<const Q8_0 *>(dn->src[0]->data),cf_scratch.q_mid,
                                    cf_scratch.counts,cf_scratch.picks,cf_scratch.active,static_cast<float *>(dn->data));
                        } else {
                            if (W<=8)
                                c_fused_down_q5_1<4><<<dim3(128,max_active),128,0,st>>>(
                                    static_cast<const Q5_1 *>(dn->src[0]->data),cf_scratch.q_mid,
                                    cf_scratch.counts,cf_scratch.picks,cf_scratch.active,static_cast<float *>(dn->data));
                            else
                                c_fused_down_q5_1<8><<<dim3(128,max_active),128,0,st>>>(
                                    static_cast<const Q5_1 *>(dn->src[0]->data),cf_scratch.q_mid,
                                    cf_scratch.counts,cf_scratch.picks,cf_scratch.active,static_cast<float *>(dn->data));
                        }
                    });
                    intercepted[is_q8?8:1]++;
                    check(cudaGetLastError());
                    intercepted[0]++;
                    i+=3;
                    begin=i+1;
                    continue;
                }
            }
            // 2. Multi-position fused weighted-sum + residual (replaces MUL + 7xADD + residual)
            if (!no_wmerge && i+15<n && op->op==GGML_OP_MUL) {
                auto *dn=op->src[0],*wt=op->src[1];
                if (dn && wt && dn->type==GGML_TYPE_F32 && dn->ne[0]==2048 && dn->ne[1]==8 && dn->ne[2]==W &&
                    ggml_is_contiguous(dn) && wt->type==GGML_TYPE_F32 && ggml_nelements(wt)==8*W && ggml_is_contiguous(wt)) {
                    bool ok=true;
                    for (int j=0;j<8 && ok;j++) {
                        auto *vw=v[i+1+j];
                        if (vw->op!=GGML_OP_VIEW || vw->src[0]!=op || vw->view_offs!=size_t(j)*2048*sizeof(float) ||
                            (j && (v[i+8+j]->op!=GGML_OP_ADD || v[i+8+j]->src[1]!=vw || v[i+8+j]->src[0]!=v[i+(j==1?1:7+j)])))
                            ok=false;
                    }
                    if (ok) {
                        auto *out=v[i+15];
                        const float *res_ptr=nullptr;
                        int end_idx=i+15;
                        if (i+16<n && v[i+16]->op==GGML_OP_ADD && (v[i+16]->src[0]==out || v[i+16]->src[1]==out)) {
                            auto *add=v[i+16];
                            auto *other=(add->src[0]==out)?add->src[1]:add->src[0];
                            if (other && other->type==GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                                ggml_nelements(other)==2048*W && ggml_is_contiguous(add) && ggml_nelements(add)==2048*W) {
                                res_ptr=static_cast<const float *>(other->data);
                                out=add;
                                end_idx=i+16;
                            }
                        }
                        if (begin<i) {
                            auto rc=flush_prefix(i);
                            if (rc!=GGML_STATUS_SUCCESS) return rc;
                        }
                        if (out->data==q_cached_src) q_cached_src=nullptr;
                        tick(4,[&]{
                            child_weighted_sum<<<dim3(8,W),256,0,cur_stream>>>(
                                static_cast<const float *>(dn->data),static_cast<const float *>(wt->data),
                                res_ptr,static_cast<float *>(out->data));
                        });
#ifdef MICRO_CHILD_DFLASH
                        if (g_dflash_ready && g_dflash_capture>0) {
                            int slot=dflash_layer_slot(out->name);
                            if (slot>=0)
                                check(cudaMemcpyAsync(g_dflash.d_hs[slot],out->data,
                                                      size_t(W)*dflash::D_MODEL*sizeof(float),
                                                      cudaMemcpyDeviceToDevice,cur_stream));
                        }
#endif
                        check(cudaGetLastError());
                        intercepted[6]++;
                        i=end_idx;
                        begin=i+1;
                        continue;
                    }
                }
            }
#ifdef MICRO_CHILD_DFLASH
            if (g_dflash_ready && g_dflash_capture>0 && dflash_layer_slot(op->name)>=0) {
                auto rc=flush_prefix(i+1);
                if (rc!=GGML_STATUS_SUCCESS) return rc;
                int slot=dflash_layer_slot(op->name);
                check(cudaMemcpyAsync(g_dflash.d_hs[slot],op->data,
                                      size_t(W)*dflash::D_MODEL*sizeof(float),
                                      cudaMemcpyDeviceToDevice,cur_stream));
                begin=i+1;
                continue;
            }
#endif
            // 3. Direct-dispatched dense projections (Q, K, V, O, router, vocab) + fallback sliced projections
            if (slice_projection(*op,3)) {
                if (begin<i) {
                    auto rc=flush_prefix(i);
                    if (rc!=GGML_STATUS_SUCCESS) return rc;
                }
                ggml_status rc=GGML_STATUS_SUCCESS;
                int db=10;
                if (op->op==GGML_OP_MUL_MAT) {
                    std::string_view wn=op->src[0]->name;
                    if (wn=="output.weight") db=9;
                    else if (wn.ends_with(".attn_q.weight")) db=1;
                    else if (wn.ends_with(".attn_k.weight")) db=5;
                    else if (wn.ends_with(".attn_v.weight")) db=6;
                    else if (wn.ends_with(".attn_output.weight")) db=7;
                    else if (wn.ends_with(".ffn_gate_inp.weight")) db=8;
                }
                auto *wt=op->src[0],*in=op->src[1];
                int cols=int(wt->ne[0]),rows=int(wt->ne[1]);
                bool can_direct=(!no_dense && op->op==GGML_OP_MUL_MAT && in->type==GGML_TYPE_F32 &&
                                 ggml_is_contiguous(in) && in->ne[1]==W && in->ne[2]==1 &&
                                 op->type==GGML_TYPE_F32 && ggml_is_contiguous(op));
                bool is_q_dense=(can_direct &&
                                 ((wt->type==GGML_TYPE_Q3_K && cols==2048 && (rows==4096 || rows==512)) ||
                                  (wt->type==GGML_TYPE_Q4_K && ((cols==2048 && rows==512) || (cols==4096 && rows==2048))) ||
                                  (wt->type==GGML_TYPE_Q6_K && cols==2048 && rows==151936)));
                bool is_router=false; // llama.cpp mul_mat_vec_f via sample_columns is both faster and exact
                if (is_router) {
                    tick(db,[&]{
                        dispatch_child_router(W,static_cast<const float *>(wt->data),
                                              static_cast<const float *>(in->data),
                                              static_cast<float *>(op->data),cur_stream);
                    });
                    if (op->data==q_cached_src) q_cached_src=nullptr;
                    check(cudaGetLastError());
                    intercepted[2]++;
                } else if (is_q_dense) {
                    tick(db,[&]{
                        if (q_cached_src!=in->data || q_cached_cols!=cols) {
                            c_quant_q8_1<<<dim3(cols/256,W),256,0,cur_stream>>>(
                                static_cast<const float *>(in->data),cf_scratch.q_in,cols);
                            q_cached_src=in->data;
                            q_cached_cols=cols;
                        }
                        dispatch_child_dense(wt->type,cols,rows,W,wt->data,cf_scratch.q_in,
                                             static_cast<float *>(op->data),cur_stream);
                    });
                    if (op->data==q_cached_src) q_cached_src=nullptr;
                    check(cudaGetLastError());
                    intercepted[2]++;
                } else {
                    tick(db,[&]{
                        if (op->op==GGML_OP_MUL_MAT_ID) {
                            for (int j=0;j<W;j++) {
                                ggml_tensor row=*op,input=*op->src[1],ids=*op->src[2],*only=&row;
                                slice_expert(row,input,ids,j,W,1);
                                auto single=ggml_graph_view(g,i,i+1);
                                single.nodes=&only;
                                rc=original(backend,&single);
                                if (rc!=GGML_STATUS_SUCCESS) break;
                            }
                        } else {
                            ggml_tensor row=*op,input=*op->src[1],*only=&row;
                            sample_columns(row,input,W);
                            auto single=ggml_graph_view(g,i,i+1);
                            single.nodes=&only;
                            rc=original(backend,&single);
                        }
                    });
                    if (op->data==q_cached_src) q_cached_src=nullptr;
                    if (rc!=GGML_STATUS_SUCCESS) return rc;
                }
                begin=i+1;
            }
        }
        if (begin<n) {
            ggml_status rc=GGML_STATUS_SUCCESS;
            tick(0,[&]{ auto suffix=ggml_graph_view(g,begin,n); rc=original(backend,&suffix); });
            if (rc!=GGML_STATUS_SUCCESS) return rc;
        }
        if (do_prof) {
            prof_calls++;
            if (prof_calls==(64/W)) {
                float ds=prof_ms[1]+prof_ms[5]+prof_ms[6]+prof_ms[7]+prof_ms[8]+prof_ms[9]+prof_ms[10];
                std::fprintf(stderr,"CW_PROF w=%d other=%.2f dense=%.2f (Q=%.2f K=%.2f V=%.2f O=%.2f rtr=%.2f voc=%.2f) gate=%.2f down=%.2f wsum=%.2f sum=%.2f\n",
                             W,prof_ms[0]/prof_calls,ds/prof_calls,
                             prof_ms[1]/prof_calls,prof_ms[5]/prof_calls,prof_ms[6]/prof_calls,
                             prof_ms[7]/prof_calls,prof_ms[8]/prof_calls,prof_ms[9]/prof_calls,
                             prof_ms[2]/prof_calls,prof_ms[3]/prof_calls,prof_ms[4]/prof_calls,
                             (prof_ms[0]+ds+prof_ms[2]+prof_ms[3]+prof_ms[4])/prof_calls);
                for (int b=0;b<12;b++) prof_ms[b]=0;
                prof_calls=0;
            }
        }
        return GGML_STATUS_SUCCESS;
        };
        int slot_idx=(W==1?0:W==4?1:W==8?2:-1);
        if (!do_graph || do_prof || slot_idx<0) return exec_width();
        auto &slot=wg_slots[slot_idx];
#ifdef MICRO_CHILD_DFLASH
        bool cap_flag=(g_dflash_ready && g_dflash_capture>0);
#else
        bool cap_flag=false;
#endif
        bool same=(slot.stream && slot.width==W && slot.capture_flag==cap_flag && int(slot.layout.size())==n);
        for (int i=0;same && i<n;i++) same=slot.layout[i].matches(*v[i]);
        if (!same) {
            if (slot.exec) { check(cudaGraphExecDestroy(slot.exec)); slot.exec=nullptr; }
            slot.layout.clear();
            slot.layout.reserve(n);
            for (int i=0;i<n;i++) slot.layout.emplace_back(*v[i]);
            slot.width=W;
            slot.capture_flag=cap_flag;
            auto rc=exec_width();
            slot.stream=cur_stream;
            g_eager++;
            return rc;
        }
        if (!slot.exec) {
            check(cudaStreamBeginCapture(slot.stream,cudaStreamCaptureModeRelaxed));
            auto rc=exec_width();
            cudaGraph_t graph;
            check(cudaStreamEndCapture(slot.stream,&graph));
            if (rc!=GGML_STATUS_SUCCESS) { cudaGraphDestroy(graph); return rc; }
            check(cudaGraphInstantiate(&slot.exec,graph,0));
            check(cudaGraphDestroy(graph));
            check(cudaGraphLaunch(slot.exec,slot.stream));
            cur_stream=slot.stream;
            g_captured++;
            return GGML_STATUS_SUCCESS;
        }
        check(cudaGraphLaunch(slot.exec,slot.stream));
        cur_stream=slot.stream;
        g_replayed++;
        return GGML_STATUS_SUCCESS;
    }
#endif
    bool is_decode=(n>500 && !std::strcmp(v[n-1]->name,"result_output") && ggml_nrows(v[n-1])==1);
    if (!is_decode) {
        if (g_instance) {
            check(cudaGraphExecDestroy(g_instance));
            g_instance=nullptr;
            g_layout.clear();
        }
        return original(backend,g);
    }
    if (!do_graph) return run_merged(backend,g,original);

    bool same=g_stream && int(g_layout.size())==n;
    for (int i=0;same && i<n;i++) same=g_layout[i].matches(*v[i]);
    if (!same) {
        if (g_instance) {
            check(cudaGraphExecDestroy(g_instance));
            g_instance=nullptr;
        }
        g_layout.clear();
        g_layout.reserve(n);
        for (int i=0;i<n;i++) g_layout.emplace_back(*v[i]);
        auto rc=run_merged(backend,g,original);
        g_stream=cur_stream;
        g_eager++;
        return rc;
    }
    if (!g_instance) {
        check(cudaStreamBeginCapture(g_stream,cudaStreamCaptureModeRelaxed));
        auto rc=run_merged(backend,g,original);
        cudaGraph_t graph;
        check(cudaStreamEndCapture(g_stream,&graph));
        if (rc!=GGML_STATUS_SUCCESS) {
            cudaGraphDestroy(graph);
            return rc;
        }
        check(cudaGraphInstantiate(&g_instance,graph,0));
        check(cudaGraphDestroy(graph));
        check(cudaGraphLaunch(g_instance,g_stream));
        g_captured++;
        return GGML_STATUS_SUCCESS;
    }
    check(cudaGraphLaunch(g_instance,g_stream));
    g_replayed++;
    return GGML_STATUS_SUCCESS;
}

extern "C" void ggml_backend_tensor_get_async(ggml_backend_t backend,const ggml_tensor *t,
                                              void *dst,size_t offset,size_t size) {
    static auto original=reinterpret_cast<decltype(&ggml_backend_tensor_get_async)>(
        dlsym(RTLD_NEXT,"ggml_backend_tensor_get_async"));
    static bool do_greedy=env_on("CHILD_GREEDY",true);
    if (do_greedy && !std::strcmp(ggml_backend_name(backend),"CUDA0") &&
        !std::strcmp(t->name,"result_output") && !offset &&
        t->type==GGML_TYPE_F32 && t->ne[0]==151936) {
        int rows=int(ggml_nrows(t));
#ifdef MICRO_CHILD_WIDTH
        if (c_score_choices && rows==c_score_width && size==size_t(rows)*151936*sizeof(float)) {
            if (!d_pick) {
                check(cudaMalloc(&d_pick,64*(g_parts+1)*sizeof(Pick)));
                check(cudaMallocHost(&h_pick_id,64*sizeof(int)));
            }
            cudaStream_t st=cur_stream?cur_stream:g_stream;
            auto logits=static_cast<const float *>(t->data);
            child_greedy<false><<<dim3(g_parts,rows),256,0,st>>>(logits,151936,d_pick);
            child_greedy<true><<<dim3(1,rows),256,0,st>>>(logits,151936,d_pick);
            for (int r=0;r<rows;r++)
                check(cudaMemcpyAsync(h_pick_id+r,&d_pick[r*(g_parts+1)+g_parts].id,sizeof(int),cudaMemcpyDeviceToHost,st));
            check(cudaStreamSynchronize(st));
            memcpy(c_score_choices,h_pick_id,rows*sizeof(int));
            c_score_choices=nullptr;
            intercepted[7]+=rows;
            return;
        }
#endif
        if (rows==1 && size==151936*sizeof(float)) {
            if (!d_pick) {
                check(cudaMalloc(&d_pick,64*(g_parts+1)*sizeof(Pick)));
                check(cudaMallocHost(&h_pick_id,64*sizeof(int)));
            }
            cudaStream_t st=cur_stream?cur_stream:g_stream;
            auto logits=static_cast<const float *>(t->data);
            child_greedy<false><<<dim3(g_parts,1),256,0,st>>>(logits,151936,d_pick);
            child_greedy<true><<<dim3(1,1),256,0,st>>>(logits,151936,d_pick);
            check(cudaMemcpyAsync(h_pick_id,&d_pick[g_parts].id,sizeof(int),cudaMemcpyDeviceToHost,st));
            check(cudaStreamSynchronize(st));
            picked_token=*h_pick_id;
            intercepted[7]++;
            return;
        }
    }
    original(backend,t,dst,offset,size);
}

__attribute__((destructor))
static void report_child_fast() {
    if (g_instance) cudaGraphExecDestroy(g_instance);
#ifdef MICRO_CHILD_WIDTH
    for (auto &s:wg_slots) if (s.exec) cudaGraphExecDestroy(s.exec);
#endif
    if (d_pick) cudaFree(d_pick);
    if (h_pick_id) cudaFreeHost(h_pick_id);
#ifdef MICRO_CHILD_DFLASH
    if (d_kv_ptrs) cudaFree(d_kv_ptrs);
#endif
    if (intercepted[0] || intercepted[1] || g_replayed)
        std::fprintf(stderr,"CHILD_FAST gate=%lld down_q5=%lld down_q8=%lld qk=%lld o=%lld v=%lld vocab=%lld merge=%lld greedy=%lld graph=%lld/%lld/%lld\n",
                     intercepted[0],intercepted[1],intercepted[8],intercepted[2],intercepted[3],intercepted[4],
                     intercepted[5],intercepted[6],intercepted[7],g_eager,g_captured,g_replayed);
}
