// Micro's GPU-resident projections on Pascal. Unlike the
// hybrid path this consumes the CUDA backend's Q8_1 blocks, not CPU Q8_K.
#include "moe_gate.h"
#include "moe_qkv.h"
#include <cuda_fp16.h>
#include <ggml.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <type_traits>

namespace {
struct Q3 {
    unsigned short sign[16],bits[32];
    unsigned char scales[12];
    __half d;
};
struct Q8 { __half d,sum; int q[8]; };
static_assert(sizeof(Q3)==110 && sizeof(Q8)==36);

__device__ unsigned pair(const unsigned short *p,int i) {
    return p[2*i] | (unsigned(p[2*i+1])<<16);
}

// One lane handles sixteen values from one Q3_K block. Four sign
// bytes become four independent masks without cross-byte borrowing.
__device__ float product(const Q3 &w,int lane,const int *x,const float *scale) {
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

// Preserve the pinned producer's four partials per lane and XOR tree.
// The one-warp variant folds those partials in registers instead of
// synchronizing a block. Both use the original router's eight indices.
template<int warps>
__global__ void micro_gate(const Q3 *__restrict__ up,const Q3 *__restrict__ gate,
                           const Q8 *__restrict__ input,const int *__restrict__ ids,float *out) {
    int thread=threadIdx.x, lane=thread%32, col=lane%16;
    int row=blockIdx.x, slot=blockIdx.y;
    int base=(ids[slot]*768+row)*8;
    float u=0,g=0;
    #pragma unroll
    for (int iwarp=0;iwarp<4/warps;iwarp++) {
        int j=iwarp*warps+thread/32;
        int b=2*j+lane/16;
        int x[4];
        float scale[4];
        #pragma unroll
        for (int i=0;i<4;i++) {
            auto &a=input[8*b+4*(col/8)+i];
            x[i]=a.q[col%8];
            scale[i]=__half2float(a.d);
        }
        u=__fadd_rn(u,product(up[base+b],col,x,scale));
        g=__fadd_rn(g,product(gate[base+b],col,x,scale));
    }
    if constexpr (warps==4) {
        __shared__ float2 partial[96];
        if (thread>=32) partial[thread-32]=make_float2(u,g);
        __syncthreads();
        if (thread>=32) return;
        #pragma unroll
        for (int k=0;k<96;k+=32) {
            u+=partial[k+lane].x;
            g+=partial[k+lane].y;
        }
    }
    for (int shift=16;shift;shift/=2) {
        u+=__shfl_xor_sync(0xffffffff,u,shift);
        g+=__shfl_xor_sync(0xffffffff,g,shift);
    }
    if (!lane) out[768*slot+row]=u*(g/(1.0f+expf(-g)));
}

// Stage the four DP4A words and FP32 scales for each lane once per
// block. Every warp then computes one row with the original XOR tree.
template<int rows,int unroll,bool stage,bool paired=true>
__global__ void grouped_gate(const Q3 *__restrict__ up,const Q3 *__restrict__ gate,
                             const Q8 *__restrict__ input,const int *__restrict__ ids,float *out) {
    int lane=threadIdx.x%32,col=lane%16;
    int row=blockIdx.x*rows+threadIdx.x/32,slot=blockIdx.y;
    int base=(paired?ids[slot]*768+row:row)*8;
    __shared__ int values[4][128];
    __shared__ float scales[4][128];
    if constexpr (stage) {
        for (int j=threadIdx.x;j<128;j+=rows*32) {
            #pragma unroll
            for (int i=0;i<4;i++) {
                auto &a=input[4*(j/8)+i];
                values[i][j]=a.q[j%8];
                scales[i][j]=__half2float(a.d);
            }
        }
        __syncthreads();
    }
    float u=0,g=0;
    #pragma unroll unroll
    for (int j=0;j<4;j++) {
        int b=2*j+lane/16;
        int x[4];
        float scale[4];
        #pragma unroll
        for (int i=0;i<4;i++) {
            if constexpr (stage) {
                x[i]=values[i][32*j+lane];
                scale[i]=scales[i][32*j+lane];
            } else {
                auto &a=input[8*b+4*(col/8)+i];
                x[i]=a.q[col%8];
                scale[i]=__half2float(a.d);
            }
        }
        u=__fadd_rn(u,product(up[base+b],col,x,scale));
        if constexpr (paired) g=__fadd_rn(g,product(gate[base+b],col,x,scale));
    }
    for (int shift=16;shift;shift/=2) {
        u+=__shfl_xor_sync(0xffffffff,u,shift);
        if constexpr (paired) g+=__shfl_xor_sync(0xffffffff,g,shift);
    }
    if (!lane) out[768*slot+row]=paired?u*(g/(1.0f+expf(-g))):u;
}

// The three Q4_K blocks of a GPU down row contribute 16 partials
// each. The backend's four-warp tree first combines blocks 0 and 2,
// then block 1 at XOR distance 16. Reproduce that order without a CTA
// barrier or 80 inactive threads per output.
struct Q4 {
    __half d,m;
    unsigned short scales[6];
    unsigned bits[32];
};
static_assert(sizeof(Q4)==144);

__device__ float down_part(const Q4 &w,const Q8 *x,int lane) {
    int group=lane/4, col=lane%4;
    unsigned a=w.bits[8*group+col],b=w.bits[8*group+col+4];
    unsigned s=w.scales[group%2],m=w.scales[group%2+2],extra=w.scales[group%2+4];
    if (group>=2) {
        s=((s&0xc0c0)>>2)|(extra&0x0f0f);
        m=((m&0xc0c0)>>2)|((extra>>4)&0x0f0f);
    }
    float sum=0,bias=0;
    #pragma unroll
    for (int i=0;i<2;i++) {
        auto &v=x[2*group+i];
        int u=v.q[col],z=v.q[4+col];
        int dot=__dp4a(int((a>>(4*i))&0x0f0f0f0f),u,0);
        dot=__dp4a(int((b>>(4*i))&0x0f0f0f0f),z,dot);
        int ones=__dp4a(0x01010101,u,__dp4a(0x01010101,z,0));
        float d=__half2float(v.d);
        sum=__fmaf_rn(float(dot*int((s>>(8*i))&63)),d,sum);
        bias=__fmaf_rn(float(ones*int((m>>(8*i))&63)),d,bias);
    }
    return __half2float(w.d)*sum-__half2float(w.m)*bias;
}

template<int width>
__global__ void micro_tail(const Q4 *__restrict__ banks,const Q8 *__restrict__ input,
                           const int *__restrict__ ids,float *out) {
    int slot=blockIdx.y, lane=threadIdx.x%width;
    int row=(blockIdx.x*128+threadIdx.x)/width;
    auto w=banks+(ids[slot]*2048+row)*3;
    auto x=input+32*slot; // 768 channels padded to 1024 in b8057
    int j=lane/16;
    float v=down_part(w[j],x+j*8,lane%16);
    if (!j) v=__fadd_rn(v,down_part(w[2],x+16,lane%16));
    if constexpr (width==16) v=__fadd_rn(v,down_part(w[1],x+8,lane));
    for (int shift=width/2;shift;shift/=2)
        v+=__shfl_xor_sync(0xffffffff,v,shift,width);
    if (!lane) out[slot*2048+row]=v;
}

struct Q6 {
    unsigned short low[64],high[32];
    signed char scales[16];
    __half d;
};
static_assert(sizeof(Q6)==210);

__device__ float vocab_part(const Q6 &w,const Q8 *x,int lane,float partial) {
    int half=lane/16,group=lane%16/8;
    unsigned lo=pair(w.low,lane),hi=pair(w.high,8*half+lane%8)>>(2*group);
    float v=0;
    #pragma unroll
    for (int i=0;i<2;i++) {
        auto &a=x[4*half+group+2*i];
        unsigned u=((lo>>(4*i))&0x0f0f0f0fu)|(((hi>>(4*i))&0x03030303u)<<4);
        int q=int((u+0x60606060u)^0x80808080u);
        int s=w.scales[8*half+lane%16/4+4*i];
        v=__fmaf_rn(__half2float(a.d),float(s*__dp4a(q,a.q[lane%8],0)),v);
    }
    // b8057 contracts the block multiply into the lane's accumulator.
    return __fmaf_rn(__half2float(w.d),v,partial);
}

// One warp per output. Keep each of the original four warp partials
// separate, including the second block per lane in the longer rows.
template<int bits,int blocks>
__global__ void micro_dense(const void *__restrict__ data,const Q8 *__restrict__ x,
                            const float *bias,float *dst) {
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    float sum=0;
    #pragma unroll
    for (int j=0;j<4;j++) {
        int b=bits==6?j:2*j+lane/16;
        float v;
        if constexpr (bits==3) {
            auto w=static_cast<const Q3 *>(data)+row*blocks;
            int values[4];
            float scale[4];
            #pragma unroll
            for (int i=0;i<4;i++) {
                auto &a=x[8*b+4*(lane%16/8)+i];
                values[i]=a.q[lane%8];
                scale[i]=__half2float(a.d);
            }
            v=product(w[b],lane%16,values,scale);
        } else if constexpr (bits==4) {
            auto w=static_cast<const Q4 *>(data)+row*blocks;
            v=down_part(w[b],x+8*b,lane%16);
            if constexpr (blocks==16) v=__fadd_rn(v,down_part(w[b+8],x+8*(b+8),lane%16));
        } else {
            auto w=static_cast<const Q6 *>(data)+row*blocks;
            v=vocab_part(w[b],x+8*b,lane,0);
            v=vocab_part(w[b+4],x+8*(b+4),lane,v);
        }
        sum=__fadd_rn(sum,v);
    }
    for (int shift=16;shift;shift/=2) sum+=__shfl_xor_sync(0xffffffff,sum,shift);
    if (!lane) dst[row]=bias?sum+bias[row]:sum;
}

#include "moe_stage.cuh"
#ifdef MICRO_MULTI
#include "moe_multi.cuh"
int sample_width=0,sample_calls=0;
#ifdef MICRO_ROUTED
int routed_calls=0;
#endif
#ifdef MICRO_FUSED
int fused_calls=0;
thread_local cudaStream_t fused_stream=nullptr;
struct FusedScratch {
    Q8 *q_in=nullptr,*q_mid=nullptr;
    int *counts=nullptr,*active=nullptr;
    unsigned short *picks=nullptr;
};
FusedScratch fused_scratch{};
#endif
#endif
#include "moe_warp.cuh"

// b8057 CUDA 12.8 launch ABI. Never interpret an unrelated kernel's
// arguments. The main program also checks the number of calls per step.
constexpr char symbol[]="_Z13mul_mat_vec_qIL9ggml_type11ELi1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char down_symbol[]="_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char query_symbol[]="_Z13mul_mat_vec_qIL9ggml_type11ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char bias_symbol[]="_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char vocab_symbol[]="_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
struct Fusion { const void *bias; const Q3 *gate; const void *gate_bias; ggml_glu_op op; };
template<class T> T arg(void *p) {
    T x;
    memcpy(&x,p,sizeof(x));
    return x;
}
GateCounts counts{};
// This buffer is independent of the backend's temporary pool, whose
// lifetime ends as soon as each individual projection is submitted.
__device__ Q8 qkv_input[64];
Q8 *packed=nullptr;
QkvOrder order;
int quantizations=0;
int mode=0,tail_mode=0,dense_mode=0,cta_mode=0;
bool checking=false;
// A failed diagnostic should not dump the resident model to disk.
[[noreturn]] void fail() {
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}
void require(bool ok,const char *message) {
    if (!ok) {
        std::fprintf(stderr,"Micro GPU gate: %s\n",message);
        fail();
    }
}
void check(cudaError_t status) { require(status==cudaSuccess,cudaGetErrorString(status)); }
}

#ifdef MICRO_MULTI
#ifdef MICRO_ROUTED
int multi_routed_calls() { return routed_calls; }
#endif
#ifdef MICRO_FUSED
int multi_fused_calls() { return fused_calls; }
void moe_fused_run(const void *up,const void *gate,const void *down,
                   const float *input,const int *ids,int width,int id_stride,
                   float *glu_out,float *down_out) {
    require(width>=4 && width<=64 && id_stride>=8,"unexpected fused width");
    if (!fused_scratch.q_in) {
        check(cudaMalloc(&fused_scratch.q_in,64*64*sizeof(Q8)));
        check(cudaMalloc(&fused_scratch.q_mid,64*8*24*sizeof(Q8)));
        check(cudaMalloc(&fused_scratch.counts,128*sizeof(int)));
        check(cudaMalloc(&fused_scratch.active,129*sizeof(int)));
        check(cudaMalloc(&fused_scratch.picks,128*64*sizeof(unsigned short)));
    }
    cudaStream_t stream=fused_stream;
    int max_active=width*8<128?width*8:128;
    moe_index<<<1,128,0,stream>>>(ids,width,id_stride,fused_scratch.counts,
                                  fused_scratch.picks,fused_scratch.active);
    moe_quant_q8_1<<<dim3(8,width),256,0,stream>>>(input,fused_scratch.q_in,2048);
    if (width<=16) {
        moe_fused_gate_up<4><<<dim3(192,max_active),128,0,stream>>>(
            static_cast<const Q3 *>(up),static_cast<const Q3 *>(gate),
            fused_scratch.q_in,fused_scratch.counts,fused_scratch.picks,fused_scratch.active,glu_out);
    } else {
        moe_fused_gate_up<8><<<dim3(192,max_active),128,0,stream>>>(
            static_cast<const Q3 *>(up),static_cast<const Q3 *>(gate),
            fused_scratch.q_in,fused_scratch.counts,fused_scratch.picks,fused_scratch.active,glu_out);
    }
    moe_quant_q8_1<<<dim3(3,width*8),256,0,stream>>>(glu_out,fused_scratch.q_mid,768);
    if (width<=8) {
        moe_fused_down<4><<<dim3(256,max_active),128,0,stream>>>(
            static_cast<const Q4 *>(down),fused_scratch.q_mid,
            fused_scratch.counts,fused_scratch.picks,fused_scratch.active,down_out);
    } else {
        moe_fused_down<8><<<dim3(256,max_active),128,0,stream>>>(
            static_cast<const Q4 *>(down),fused_scratch.q_mid,
            fused_scratch.counts,fused_scratch.picks,fused_scratch.active,down_out);
    }
    check(cudaGetLastError());
    fused_calls++;
}
#endif
#ifdef MICRO_FUSED
template<int T>
void launch_dense_wide(bool q3,bool q6,unsigned blocks,dim3 grid,const void *w,const Q8 *x,
                       float *dst,cudaStream_t stream) {
    dim3 tiles(grid.x/8,grid.z/T);
    if (q3) multi_dense_wide<T,8><<<tiles,256,0,stream>>>(static_cast<const Q3 *>(w),x,dst);
    else if (q6) multi_dense_wide<T,8><<<tiles,256,0,stream>>>(static_cast<const Q6 *>(w),x,dst);
    else if (blocks==16) multi_dense_wide<T,16><<<tiles,256,0,stream>>>(static_cast<const Q4 *>(w),x,dst);
    else multi_dense_wide<T,8><<<tiles,256,0,stream>>>(static_cast<const Q4 *>(w),x,dst);
}
#endif
int multi_begin(int width) {
#ifdef MICRO_ROUTED
    routed_calls=0;
#endif
#ifdef MICRO_FUSED
    fused_calls=0;
#endif
    int n=sample_calls;
    sample_calls=0;
    sample_width=width;
    return n;
}
#endif

void gate_begin(int setting,int tail,int dense,bool audit,int cta) {
    require(setting>=0 && setting<=2,"invalid setting");
    require(tail>=0 && tail<=2,"invalid down setting");
    require(dense>=0 && dense<=3,"invalid dense setting");
    require(cta>=0 && cta<=6 && (cta<5 || tail==2) && (!cta || dense) && (cta<2 || setting==2) &&
            (cta<3 || dense==1),"invalid CTA policy");
#ifdef MICRO_GRAPH
    require(cta!=6,"QKV reuse requires eager submission");
#endif
    if (cta==6 && !packed) check(cudaGetSymbolAddress(reinterpret_cast<void **>(&packed),qkv_input));
    quantizations=0;
    cta_mode=cta;
    mode=setting;
    tail_mode=tail;
    dense_mode=dense;
    checking=audit;
    counts={};
}

GateCounts gate_end(int steps) {
    require(!mode || counts.launches==22*steps,"incomplete GPU gate coverage");
    require(!tail_mode || counts.tail_launches==22*steps,"incomplete GPU down coverage");
    int expected[]={0,96,190,191};
    int extra=cta_mode>=3?48+(cta_mode>=4):0;
    if (counts.dense_launches!=(expected[dense_mode]+extra)*steps) {
        std::fprintf(stderr,"Dense launch mismatch: %d for %d steps\n",counts.dense_launches,steps);
        fail();
    }
    int staged=cta_mode>=2?118:cta_mode?96:0;
    if (cta_mode==5) staged+=22;
    require(counts.cta_launches==(staged+extra)*steps,"incomplete staged projections");
    if (cta_mode==6)
        require(order.complete() && quantizations==167*steps && counts.qkv_reused==96*steps &&
                counts.qkv_checked==(checking?96*steps*int(sizeof(qkv_input)):0),"incomplete QKV reuse");
    mode=tail_mode=dense_mode=cta_mode=0;
    return counts;
}

#ifdef MICRO_GRAPH
GateCounts graph_counts() { return counts; }
void graph_add(const GateCounts &delta) {
    require(!checking,"capture during projection audit");
    counts.launches+=delta.launches;
    counts.tail_launches+=delta.tail_launches;
    counts.dense_launches+=delta.dense_launches;
    counts.cta_launches+=delta.cta_launches;
}
#endif

#ifdef MICRO_PAGES
namespace {
__constant__ int page_slots[22*128];
PageRoutes routes;
bool remap=false;
__global__ void translate_ids(int *ids,int layer,int n) {
    int t=blockIdx.x*128+threadIdx.x;
    if (t<n*8) {
        int &id=ids[t/8*128+t%8];
        id=page_slots[128*(layer-26)+id];
    }
}
}
void pages_start(const int *slots) {
    check(cudaMemcpyToSymbol(page_slots,slots,sizeof(page_slots)));
    remap=true;
}
void pages_prompt(int tokens) {
    routes.prompt(tokens);
}
void pages_score(int width) {
    routes.score(width);
}
void pages_check(int steps) {
    require(!remap || routes.finish_decode(steps),"unexpected routed page coverage");
}
#endif

extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t stream) {
#ifdef MICRO_GRAPH
    graph_stream(stream);
#endif
#ifdef MICRO_FUSED
    fused_stream=stream;
#endif
    using Launch=cudaError_t (*)(const void *,dim3,dim3,void **,size_t,cudaStream_t);
    static auto launch=reinterpret_cast<Launch>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    require(launch!=nullptr,"CUDA dispatch unavailable");
#ifdef MICRO_MULTI
#ifdef MICRO_ROUTED
    if (sample_width>=4 && grid.z==4 && grid.y==8 && (grid.x==768 || grid.x==2048) &&
        block.x==32 && block.y==4 && block.z==1 && !sm) {
        constexpr char q3[]="_Z13mul_mat_vec_qIL9ggml_type11ELi1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
        constexpr char q4[]="_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb1EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
        const char *name;
        check(cudaFuncGetName(&name,fn));
        bool down=grid.x==2048;
        require(!strcmp(name,down?q4:q3),"unexpected grouped expert kernel");
        auto w=arg<const void *>(args[0]);
        auto x=arg<const Q8 *>(args[1]);
        auto ids=arg<const int *>(args[2]);
        auto dst=arg<float *>(args[4]);
        require(w && x && ids && dst && arg<unsigned>(args[5])==(down?768:2048) &&
                arg<uint3>(args[6]).z==(down?8:1) && arg<unsigned>(args[7])==(down?3:8) &&
                arg<unsigned>(args[8])==(down?256:64) && arg<unsigned>(args[9])==grid.x*8 &&
                arg<unsigned>(args[11])==6144 && arg<unsigned>(args[12])==(down?32:64) &&
                arg<unsigned>(args[13])==grid.x && arg<unsigned>(args[18])==128,
                "unexpected routed sample strides");
        if (down) multi_routed<<<dim3(128,32),256,0,stream>>>(static_cast<const Q4 *>(w),x,ids,dst);
        else multi_routed<<<dim3(96,32),256,0,stream>>>(static_cast<const Q3 *>(w),x,ids,dst);
        routed_calls++;
        return cudaGetLastError();
    }
#endif
    if (sample_width>=4 && grid.z==unsigned(sample_width) && grid.y==1 &&
        block.x==32 && block.y==4 && block.z==1 && !sm) {
        const char *name;
        check(cudaFuncGetName(&name,fn));
        bool q3=!strcmp(name,query_symbol),q4=!strcmp(name,down_symbol),q6=!strcmp(name,vocab_symbol);
        if (q3 || q4 || q6) {
            auto w=arg<const void *>(args[0]);
            auto x=arg<const Q8 *>(args[1]);
            auto dst=arg<float *>(args[4]);
            unsigned blocks=grid.x==2048?16:8;
            require(w && x && dst && !arg<const int *>(args[2]) && !(grid.z%4) &&
                    arg<unsigned>(args[5])==256*blocks && arg<unsigned>(args[7])==blocks &&
                    arg<uint3>(args[14]).z==grid.z && arg<unsigned>(args[16])==8*blocks &&
                    arg<unsigned>(args[17])==grid.x &&
                    ((q3 && (grid.x==4096 || grid.x==512)) || (q4 && (grid.x==512 || grid.x==2048)) ||
                     (q6 && grid.x==151936)),"unexpected independent sample layout");
#ifdef MICRO_FUSED
            if (!(grid.z%16)) launch_dense_wide<16>(q3,q6,blocks,grid,w,x,dst,stream);
            else if (!(grid.z%8)) launch_dense_wide<8>(q3,q6,blocks,grid,w,x,dst,stream);
            else launch_dense_wide<4>(q3,q6,blocks,grid,w,x,dst,stream);
#else
            dim3 tiles(grid.x/8,grid.z/4);
            if (q3) multi_dense<8><<<tiles,256,0,stream>>>(static_cast<const Q3 *>(w),x,dst);
            else if (q6) multi_dense<8><<<tiles,256,0,stream>>>(static_cast<const Q6 *>(w),x,dst);
            else if (blocks==16) multi_dense<16><<<tiles,256,0,stream>>>(static_cast<const Q4 *>(w),x,dst);
            else multi_dense<8><<<tiles,256,0,stream>>>(static_cast<const Q4 *>(w),x,dst);
#endif
            sample_calls++;
            return cudaGetLastError();
        }
    }
#endif
#ifdef MICRO_PAGES
    if (remap && block.x==32 && block.y==4 && block.z==1 && grid.y==1 && grid.z==1 && grid.x<=32) {
        const char *name;
        check(cudaFuncGetName(&name,fn));
        if (!strcmp(name,"_Z13topk_moe_cudaILi128ELb0EEvPKfPfPiS2_iiff15topk_moe_config")) {
            int n=arg<int>(args[4]);
            int layer=routes.take(n);
            require(layer>=0 && arg<int>(args[5])==8,"unexpected top-k layout");
            check(launch(fn,grid,block,args,sm,stream));
            if (layer>=26) {
                translate_ids<<<(n+15)/16,128,0,stream>>>(arg<int *>(args[2]),layer,n);
                check(cudaGetLastError());
            }
            return cudaSuccess;
        }
    }
#endif
    if (cta_mode==6 && grid.x==8 && grid.y==1 && grid.z==1 && block.x==256 && block.y==1 && block.z==1 && !sm) {
        static const void *quant=nullptr;
        if (fn!=quant) {
            const char *name;
            check(cudaFuncGetName(&name,fn));
            if (!strcmp(name,"_Z13quantize_q8_1PKfPvlllllj5uint3")) quant=fn;
        }
        if (fn==quant) {
            // The first 26 layers pack Q,V,K; the last 22 also pack
            // a gate/up input. The remaining row is the vocabulary.
            int i=quantizations++%167;
            if (i==166 || (i>=78 && (i-78)%4==3)) {
                require(order.complete(),"unfinished attention before gate or vocabulary");
                return launch(fn,grid,block,args,sm,stream);
            }
            require(arg<long>(args[2])==2048 && arg<long>(args[6])==2048 &&
                    arg<unsigned>(args[7])==1 && arg<uint3>(args[8]).z==1,"unexpected QKV quantizer");
            auto action=order.quant(arg<const float *>(args[0]),arg<void *>(args[1]),stream);
            require(action!=QkvOrder::invalid,"QKV activation changed");
            if (action==QkvOrder::first) {
                void *forward[9];
                memcpy(forward,args,sizeof forward);
                forward[1]=&packed;
                return launch(fn,grid,block,forward,sm,stream);
            }
            counts.qkv_reused++;
            if (checking) {
                unsigned char stock[sizeof(qkv_input)],saved[sizeof(qkv_input)];
                check(launch(fn,grid,block,args,sm,stream));
                check(cudaMemcpyAsync(stock,order.buffer,sizeof stock,cudaMemcpyDeviceToHost,stream));
                check(cudaMemcpyAsync(saved,packed,sizeof saved,cudaMemcpyDeviceToHost,stream));
                check(cudaStreamSynchronize(stream));
                require(!memcmp(stock,saved,sizeof saved),"QKV packed input mismatch");
                counts.qkv_checked+=sizeof saved;
            }
            return cudaSuccess;
        }
    }
    void *projection[19];
    if (cta_mode==6 && order.pending) {
        require(grid.y==1 && grid.z==1 && block.x==32 && block.y==4 && block.z==1 && !sm,
                "unexpected launch after QKV packing");
        static const void *known[3]{};
        if (fn!=known[order.next]) {
            const char *name;
            check(cudaFuncGetName(&name,fn));
            constexpr char q5[]="_Z13mul_mat_vec_qIL9ggml_type13ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
            require(order.next==1?(!strcmp(name,down_symbol) || !strcmp(name,q5)):!strcmp(name,query_symbol),
                    "unexpected QKV projection type");
            known[order.next]=fn;
        }
        require(order.project(grid.x,arg<const Q8 *>(args[1]),stream) && !arg<const int *>(args[2]) &&
                arg<unsigned>(args[5])==2048,"unexpected QKV consumer");
        // Replace only this launch's argument pointer. CUDA copies the
        // argument bytes during submission, before the next group.
        memcpy(projection,args,sizeof projection);
        projection[1]=&packed;
        args=projection;
    }
    bool dense=grid.y==1 && dense_mode && (grid.x==4096 || grid.x==512 ||
               (grid.x==2048 && (dense_mode>=2 || cta_mode>=3)) ||
               (grid.x==151936 && (dense_mode>=3 || cta_mode>=4)));
    bool down=grid.y==8 && grid.x==2048 && tail_mode;
    if ((!dense && !down && !(grid.y==8 && grid.x==768 && mode)) ||
            grid.z!=1 || block.x!=32 || block.y!=4 || block.z!=1 || sm)
        return launch(fn,grid,block,args,sm,stream);
    static const void *matched[5]{};
    int kind=down?1:0;
    if (dense) {
        if (fn==matched[2]) kind=2;
        else if (fn==matched[1]) kind=1;
        else if (fn==matched[3]) kind=3;
        else if (fn==matched[4]) kind=4;
        else {
            const char *name;
            check(cudaFuncGetName(&name,fn));
            if (!strcmp(name,query_symbol)) kind=2;
            else if (!strcmp(name,down_symbol)) kind=1;
            else if (!strcmp(name,bias_symbol)) kind=3;
            else if (!strcmp(name,vocab_symbol)) kind=4;
            else return launch(fn,grid,block,args,sm,stream);
            matched[kind]=fn;
        }
        if (dense_mode<2 && kind!=2 && (cta_mode<3 || grid.x==512)) return launch(fn,grid,block,args,sm,stream);
    } else if (fn!=matched[kind]) {
        const char *name;
        check(cudaFuncGetName(&name,fn));
        if (strcmp(name,down?down_symbol:symbol)) return launch(fn,grid,block,args,sm,stream);
        matched[kind]=fn;
    }
    auto weights=arg<const void *>(args[0]);
    auto x=arg<const Q8 *>(args[1]);
    auto ids=arg<const int *>(args[2]);
    auto f=arg<Fusion>(args[3]);
    auto dst=arg<float *>(args[4]);
    if (dense) {
        unsigned cols=grid.x==2048?4096:2048;
        require(weights && x && !ids && dst && !f.gate && !f.gate_bias && (bool(f.bias)==(kind==3)) &&
                ((kind==2 && (grid.x==4096 || grid.x==512)) || (kind==1 && (grid.x==512 || grid.x==2048)) ||
                 (kind==3 && grid.x==2048) || (kind==4 && grid.x==151936)) &&
                arg<unsigned>(args[5])==cols && arg<unsigned>(args[7])==cols/256,"unexpected dense layout");
    } else require(weights && x && ids && dst && !f.bias && !f.gate_bias &&
            (down?!f.gate:f.gate && f.op==GGML_GLU_OP_SWIGLU) &&
            arg<unsigned>(args[5])==(down?768:2048) && arg<uint3>(args[6]).z==(down?8:1) &&
            arg<unsigned>(args[7])==(down?3:8) && arg<unsigned>(args[11])==6144 &&
            (!down || arg<unsigned>(args[12])==32) && arg<unsigned>(args[13])==grid.x,"unexpected expert layout");
    int outputs=grid.x*grid.y;
    // The split client has one submitting thread. Keep the audit buffers
    // off the hot launch stack, including for pass-through kernels.
    static float reference[151936],actual[151936];
    if (checking) {
        check(launch(fn,grid,block,args,sm,stream));
        check(cudaMemcpyAsync(reference,dst,outputs*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
    }
    if (dense) {
        auto bias=static_cast<const float *>(f.bias);
        auto blocks=grid.x/4;
        if (kind==2 && cta_mode) {
            grouped_gate<8,2,true,false><<<grid.x/8,256,0,stream>>>(
                static_cast<const Q3 *>(weights),nullptr,x,nullptr,dst);
            counts.cta_launches++;
        } else if (cta_mode>=4 && kind==4) {
            staged_dense<8,8,4><<<grid.x/8,256,0,stream>>>(static_cast<const Q6 *>(weights),x,bias,dst);
            counts.cta_launches++;
        } else if (cta_mode>=3 && grid.x==2048) {
            staged_dense<16,4,4><<<blocks,128,0,stream>>>(static_cast<const Q4 *>(weights),x,bias,dst);
            counts.cta_launches++;
        } else if (kind==2) micro_dense<3,8><<<blocks,128,0,stream>>>(weights,x,bias,dst);
        else if (kind==4) micro_dense<6,8><<<blocks,128,0,stream>>>(weights,x,bias,dst);
        else if (grid.x==2048) micro_dense<4,16><<<blocks,128,0,stream>>>(weights,x,bias,dst);
        else micro_dense<4,8><<<blocks,128,0,stream>>>(weights,x,bias,dst);
    } else if (down) {
        auto w=static_cast<const Q4 *>(weights);
        if (cta_mode==5) {
            staged_down<8><<<dim3(256,8),128,0,stream>>>(w,x,ids,dst);
            counts.cta_launches++;
        } else if (tail_mode==1) micro_tail<32><<<dim3(512,8),128,0,stream>>>(w,x,ids,dst);
        else micro_tail<16><<<dim3(256,8),128,0,stream>>>(w,x,ids,dst);
    } else {
        auto up=static_cast<const Q3 *>(weights);
        if (cta_mode>=2) {
            if (cta_mode==5) striped_gate<8,2,false><<<dim3(96,8),256,0,stream>>>(up,f.gate,x,ids,dst);
            else grouped_gate<4,4,true><<<dim3(192,8),128,0,stream>>>(up,f.gate,x,ids,dst);
            counts.cta_launches++;
        } else if (mode==1) micro_gate<4><<<grid,128,0,stream>>>(up,f.gate,x,ids,dst);
        else micro_gate<1><<<grid,32,0,stream>>>(up,f.gate,x,ids,dst);
    }
    check(cudaGetLastError());
    int launches=++(dense?counts.dense_launches:down?counts.tail_launches:counts.launches);
    if (checking) {
        check(cudaMemcpyAsync(actual,dst,outputs*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (int i=0;i<outputs;i++) if (memcmp(reference+i,actual+i,sizeof(float))) {
            std::fprintf(stderr,"%s mismatch launch=%d row=%d reference=%a actual=%a\n",
                         dense?"Dense":down?"Down":"Gate",launches,i,reference[i],actual[i]);
            fail();
        }
        (dense?counts.dense_checked:down?counts.tail_checked:counts.checked)+=outputs;
    }
    return cudaSuccess;
}
