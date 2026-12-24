#include "../gpu/kernels.cu"
#include "context.hpp"

// Reuse each K and V load across adjacent queries without changing the
// causal support, QK summation, softmax tree, or eight ordered V partials.
template<int T,bool Fork=false>
__device__ __forceinline__ void attend_group(const int *state,const float *qkv,
        const float *keys,const float *values,Quant *out,int first,int end,int primary=0,int split=0) {
    __shared__ float score[T][cache_positions];
    __shared__ float partial[T][8][128];
    int tid=threadIdx.x,warp=tid/32,lane=tid%32,h=blockIdx.x;
    int index=blockIdx.y*T,skip=0;
    if (Fork) {
        if (index<primary) end=primary;
        else {
            index=primary+(blockIdx.y-(primary+T-1)/T)*T;
            skip=primary-split;
        }
    }
    int t=first+index,base=state[0];
    int count=base+t+1-skip,limit=count+min(T,end-t)-1;
#ifdef FLASH_DRAFT
    // Bidirectional only inside the DFlash draft's mask block. The 8B
    // verifier always uses a separate, causal attention module.
    count=limit=state[0]+end;
#endif
    int offset=h/(HEADS/8)*cache_positions*128;
    keys+=offset;
    values+=offset;
    float q[T][4],peak[T];
    #pragma unroll
    for (int i=0;i<T;i++) {
        peak[i]=-3.4028234e38f;
        #pragma unroll
        for (int j=0;j<4;j++) q[i][j]=qkv[min(t+i,end-1)*qkv_width+h*128+lane+j*32];
    }
    #pragma unroll 2
    for (int p=warp;p<limit;p+=8) {
        float dots[T]={};
        #pragma unroll
        for (int j=0;j<4;j++) {
            int at=Fork && p>=base+split?p+skip:p;
            float k=keys[at*128+lane+j*32];
            #pragma unroll
            for (int i=0;i<T;i++) dots[i]=fmaf(q[i][j],k,dots[i]);
        }
        #pragma unroll
        for (int i=0;i<T;i++) {
            float s=warp_reduce(dots[i])*0.08838834764831845f;
            if (p<count+i) peak[i]=fmaxf(peak[i],s);
            if (!lane) score[i][p]=s;
        }
    }
    float inv[T];
    #pragma unroll
    for (int i=0;i<T;i++) {
        float top=reduce<true>(peak[i]);
        float total=0;
        for (int p=tid;p<limit;p+=256) {
            float s=p<count+i?expf(score[i][p]-top):0.f;
            score[i][p]=s;
            total+=s;
        }
        inv[i]=1.f/reduce(total);
    }
    float acc[T][4]={};
    #pragma unroll 2
    for (int p=warp;p<limit;p+=8) {
        int at=Fork && p>=base+split?p+skip:p;
        float4 value=reinterpret_cast<const float4 *>(values)[at*32+lane];
        #pragma unroll
        for (int i=0;i<T;i++) {
            float s=score[i][p]*inv[i];
            acc[i][0]=fmaf(s,value.x,acc[i][0]);
            acc[i][1]=fmaf(s,value.y,acc[i][1]);
            acc[i][2]=fmaf(s,value.z,acc[i][2]);
            acc[i][3]=fmaf(s,value.w,acc[i][3]);
        }
    }
    #pragma unroll
    for (int i=0;i<T;i++) {
        reinterpret_cast<float4 *>(partial[i][warp])[lane]=
            make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
    }
    __syncthreads();
    if (tid<128) {
        #pragma unroll
        for (int i=0;i<T;i++) {
            float v=0;
            #pragma unroll
            for (int j=0;j<8;j++) v+=partial[i][j][tid];
            if (t+i<end) pack(out+index+i,h*128+tid,v);
        }
    }
}

#define BLOCK(T) \
extern "C" __global__ void block_##T(const int *state,const float *qkv,const float *keys, \
        const float *values,Quant *out,int first,int end) { \
    attend_group<T>(state,qkv,keys,values,out,first,end); \
}
BLOCK(1)
BLOCK(2)
#ifndef MICRO_LONG
BLOCK(4)
#endif

#if defined(SHORT_ATTN)
// Stage the eight warp maxima for all queries together. The second pass
// through shared memory reduces the softmax denominators in the original
// 256-thread order. Each V partial still visits every eighth token.
template<int T,int Mode,bool Fork=false,bool Multi=false,int Capacity=512>
__device__ __forceinline__ void short_attention(const int *state,const float *qkv,
        const float *keys,const float *values,Quant *out,int first,int end,int primary=0,int split=0,
        int siblings=0) {
    __shared__ float score[T][Capacity],scratch[T][8];
    int tid=threadIdx.x,warp=tid/32,lane=tid%32,h=blockIdx.x;
    int start=first+blockIdx.y*T,base=state[0],skip=0;
    if constexpr (Fork) {
        if (start<primary) end=primary;
        else {
            start=primary+(blockIdx.y-(primary+T-1)/T)*T;
            if constexpr (Multi) {
                #pragma unroll
                for (int j=0;j<2;j++) {
                    int next=(siblings>>(j*16))&255;
                    if (next && start>=next) {
                        start-=((T-(next-primary)%T)%T);
                        primary=next;
                        split=(siblings>>(j*16+8))&255;
                    } else if (next) end=min(end,next);
                }
            }
            skip=primary-split;
        }
    }
    int count=base+start+1-skip,limit=base+min(start+T,end)-skip;
    int offset=h/(HEADS/8)*cache_positions*128;
    keys+=offset;
    values+=offset;
    float q[T][4],peak[T];
    #pragma unroll
    for (int i=0;i<T;i++) {
        int token=start+(Mode==2?i^(lane/(32/T)):i);
        peak[i]=-3.4028234e38f;
        #pragma unroll
        for (int j=0;j<4;j++) q[i][j]=qkv[min(token,end-1)*qkv_width+h*128+lane+j*32];
    }
    #pragma unroll 2
    for (int p=warp;p<limit;p+=8) {
        float dot[T]={};
        #pragma unroll
        for (int j=0;j<4;j++) {
            int at=Fork && p>=base+split?p+skip:p;
            float k=keys[at*128+lane+j*32];
            #pragma unroll
            for (int i=0;i<T;i++) dot[i]=fmaf(q[i][j],k,dot[i]);
        }
        if constexpr (Mode==2) {
            #pragma unroll
            for (int m=T/2;m;m/=2) {
                #pragma unroll
                for (int i=0;i<m;i++) dot[i]+=__shfl_xor_sync(0xffffffff,dot[i+m],m*(32/T));
            }
            float d=dot[0];
            #pragma unroll
            for (int m=16/T;m;m/=2) d+=__shfl_xor_sync(0xffffffff,d,m);
            float s=d*0.08838834764831845f;
            int i=lane/(32/T);
            if (p<count+i) peak[0]=fmaxf(peak[0],s);
            if (!(lane%(32/T))) score[i][p]=s;
        } else {
            #pragma unroll
            for (int i=0;i<T;i++) {
                float s=warp_reduce(dot[i])*0.08838834764831845f;
                if (p<count+i) peak[i]=fmaxf(peak[i],s);
                if (!lane) score[i][p]=s;
            }
        }
    }
    if (Mode==2) {
        if (!(lane%(32/T))) scratch[lane/(32/T)][warp]=peak[0];
    } else {
        #pragma unroll
        for (int i=0;i<T;i++) if (!lane) scratch[i][warp]=peak[i];
    }
    __syncthreads();
    float total[T]={};
    #pragma unroll
    for (int i=0;i<T;i++) {
        float top=warp_reduce<true>(lane<8?scratch[i][lane]:-3.4028234e38f);
        #pragma unroll
        for (int p=tid;p<Capacity;p+=256) if (p<limit) {
            float s=p<count+i?expf(score[i][p]-top):0.f;
            score[i][p]=s;
            total[i]+=s;
        }
        total[i]=warp_reduce(total[i]);
    }
    __syncthreads();
    #pragma unroll
    for (int i=0;i<T;i++) if (!lane) scratch[i][warp]=total[i];
    __syncthreads();
    float inv[T],acc[T][4]={};
    #pragma unroll
    for (int i=0;i<T;i++) inv[i]=1.f/warp_reduce(lane<8?scratch[i][lane]:0.f);
    #pragma unroll 4
    for (int p=warp;p<limit;p+=8) {
        int at=Fork && p>=base+split?p+skip:p;
        float4 v=reinterpret_cast<const float4 *>(values)[at*32+lane];
        #pragma unroll
        for (int i=0;i<T;i++) {
            float s=score[i][p]*inv[i];
            acc[i][0]=fmaf(s,v.x,acc[i][0]);
            acc[i][1]=fmaf(s,v.y,acc[i][1]);
            acc[i][2]=fmaf(s,v.z,acc[i][2]);
            acc[i][3]=fmaf(s,v.w,acc[i][3]);
        }
    }
    // After the final V read the score buffer is dead. Reuse it for the
    // ordered warp partials so four 2K queries fit in Pascal shared memory.
    float (*partial)[8][128];
    if constexpr (Capacity>=1024) {
        __syncthreads();
        partial=reinterpret_cast<float (*)[8][128]>(score);
    } else {
        __shared__ float separate[T][8][128];
        partial=separate;
    }
    #pragma unroll
    for (int i=0;i<T;i++) {
        reinterpret_cast<float4 *>(partial[i][warp])[lane]=
            make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
    }
    __syncthreads();
    #pragma unroll
    for (int i=0;i<T;i++) {
        int col=Mode==3?(tid%128):tid;
        if ((Mode==3?tid/128==i%2:tid<128) && start+i<end) {
            float v=0;
            #pragma unroll
            for (int j=0;j<8;j++) v+=partial[i][j][col];
            pack(out+start-first+i,h*128+col,v);
        }
    }
}
#define SHORT(M,T) \
extern "C" __global__ void block_##M##T(const int *state,const float *qkv,const float *keys, \
        const float *values,Quant *out,int first,int end) { \
    short_attention<T,M>(state,qkv,keys,values,out,first,end); \
}
SHORT(1,2)
SHORT(1,4)
SHORT(2,2)
SHORT(2,4)
SHORT(3,2)
SHORT(3,4)
#ifdef MICRO_LONG
#define LONG_TILE(T) \
extern "C" __global__ void block_4##T(const int *state,const float *qkv,const float *keys, \
        const float *values,Quant *out,int first,int end) { \
    short_attention<T,2,false,false,cache_positions>(state,qkv,keys,values,out,first,end); \
}
LONG_TILE(2)
LONG_TILE(4)
extern "C" __global__ void long_fork(const int *state,const float *qkv,const float *keys,
        const float *values,Quant *out,int end,int primary,int split) {
    short_attention<4,2,true,false,cache_positions>(state,qkv,keys,values,out,0,end,primary,split);
}
#endif
extern "C" __global__ void short_fork(const int *state,const float *qkv,const float *keys,
        const float *values,Quant *out,int end,int primary,int split) {
    short_attention<4,2,true>(state,qkv,keys,values,out,0,end,primary,split);
}
#ifdef SIBLINGS
extern "C" __global__ void sibling_attention(const int *state,const float *qkv,const float *keys,
        const float *values,Quant *out,int end,int primary,int split,int siblings) {
    short_attention<4,2,true,true>(state,qkv,keys,values,out,0,end,primary,split,siblings);
}
#endif
#endif

#ifdef TARGET_FORK
extern "C" __global__ void fork_attention(const int *state,const float *qkv,const float *keys,
        const float *values,Quant *out,int end,int primary,int split) {
    attend_group<2,true>(state,qkv,keys,values,out,0,end,primary,split);
}

// Both suffixes occupy different physical cache slots, but use the same
// RoPE phase for equal logical depths.
template<bool Multi>
__device__ __forceinline__ void rotate_path(const int *state,float *qkv,const float *norm,
        const float *phase,float *keys,float *values,int primary,int split,int siblings) {
    int t=blockIdx.y,h=blockIdx.x,j=threadIdx.x;
    int p=state[0]+t;
    float *head=qkv+t*qkv_width+h*128;
    float a=head[j],b=head[j+64];
    float inv=rsqrtf(reduce(__fmaf_rn(a,a,__fmul_rn(b,b)))/128.f+1e-6f);
    norm+=h>=HEADS?128:0;
    a*=inv*norm[j];
    b*=inv*norm[j+64];
    if constexpr (Multi) {
        #pragma unroll
        for (int j=0;j<2;j++) {
            int next=(siblings>>(j*16))&255;
            if (next && t>=next) {
                primary=next;
                split=(siblings>>(j*16+8))&255;
            }
        }
    }
    int depth=p-(t>=primary?primary-split:0);
    float cs=phase[depth*128+j*2],sn=phase[depth*128+j*2+1];
    float *dst=head;
    if (h>=HEADS) {
        int base=((h-HEADS)*cache_positions+p)*128;
        dst=keys+base;
        values[base+j]=head[1024+j];
        values[base+j+64]=head[1024+j+64];
    }
    // Match the target cubin: round b's product before either FMA.
    // Adding sibling indexing can otherwise reverse the contraction.
    dst[j]=__fmaf_rn(a,cs,-__fmul_rn(b,sn));
    dst[j+64]=__fmaf_rn(a,sn,__fmul_rn(b,cs));
}

extern "C" __global__ void fork_rotate(const int *state,float *qkv,const float *norm,
        const float *phase,float *keys,float *values,int primary,int split) {
    rotate_path<false>(state,qkv,norm,phase,keys,values,primary,split,0);
}
#ifdef SIBLINGS
extern "C" __global__ void sibling_rotate(const int *state,float *qkv,const float *norm,
        const float *phase,float *keys,float *values,int primary,int split,int siblings) {
    rotate_path<true>(state,qkv,norm,phase,keys,values,primary,split,siblings);
}
#endif

extern "C" __global__ void compact_path_kernel(float4 *keys,float4 *values,float4 *data,
        int src,int dst,int count) {
    int head=blockIdx.x,tid=threadIdx.x;
    // Disjoint source and destination spans, one block per KV head.
    if (head<36*8) {
        for (int i=tid;i<count*32;i+=blockDim.x) {
            int pos=head*cache_positions*32+i;
            keys[pos+dst*32]=keys[pos+src*32];
            values[pos+dst*32]=values[pos+src*32];
        }
    } else if (data) {
        int base=(head-36*8)*cache_positions*1024;
        for (int i=tid;i<count*1024;i+=blockDim.x)
            data[base+dst*1024+i]=data[base+src*1024+i];
    }
}
#endif
