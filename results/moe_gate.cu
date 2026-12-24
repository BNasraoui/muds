// Micro's 2048 -> 768 fused GPU expert projection on Pascal. Unlike the
// hybrid path this consumes the CUDA backend's Q8_1 blocks, not CPU Q8_K.
#include "moe_gate.h"
#include <cuda_fp16.h>
#include <ggml.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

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

// b8057 CUDA 12.8 launch ABI. Never interpret an unrelated kernel's
// arguments. The main program also checks the number of calls per step.
constexpr char symbol[]="_Z13mul_mat_vec_qIL9ggml_type11ELi1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
struct Fusion { const void *bias; const Q3 *gate; const void *gate_bias; ggml_glu_op op; };
template<class T> T arg(void *p) {
    T x;
    memcpy(&x,p,sizeof(x));
    return x;
}
GateCounts counts{};
int mode=0;
bool checking=false;
constexpr int outputs=768*8;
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

void gate_begin(int setting,bool audit) {
    require(setting>=0 && setting<=2,"invalid setting");
    mode=setting;
    checking=audit;
    counts={};
}

GateCounts gate_end(int steps) {
    require(!mode || counts.launches==22*steps,"incomplete GPU gate coverage");
    mode=0;
    return counts;
}

extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t stream) {
    using Launch=cudaError_t (*)(const void *,dim3,dim3,void **,size_t,cudaStream_t);
    static auto launch=reinterpret_cast<Launch>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    require(launch!=nullptr,"CUDA dispatch unavailable");
    if (!mode || grid.x!=768 || grid.y!=8 || grid.z!=1 || block.x!=32 || block.y!=4 || block.z!=1 || sm)
        return launch(fn,grid,block,args,sm,stream);
    static const void *matched=nullptr;
    if (fn!=matched) {
        const char *name;
        check(cudaFuncGetName(&name,fn));
        if (strcmp(name,symbol)) return launch(fn,grid,block,args,sm,stream);
        matched=fn;
    }
    auto up=arg<const Q3 *>(args[0]);
    auto x=arg<const Q8 *>(args[1]);
    auto ids=arg<const int *>(args[2]);
    auto f=arg<Fusion>(args[3]);
    auto dst=arg<float *>(args[4]);
    require(up && x && ids && dst && f.gate && !f.bias && !f.gate_bias && f.op==GGML_GLU_OP_SWIGLU &&
            arg<unsigned>(args[5])==2048 && arg<uint3>(args[6]).z==1 && arg<unsigned>(args[7])==8 &&
            arg<unsigned>(args[11])==6144 && arg<unsigned>(args[13])==768,"unexpected fused layout");
    // The split client has one submitting thread. Keep the audit buffers
    // off the hot launch stack, including for pass-through kernels.
    static float reference[outputs],actual[outputs];
    if (checking) {
        check(launch(fn,grid,block,args,sm,stream));
        check(cudaMemcpyAsync(reference,dst,sizeof(reference),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
    }
    if (mode==1) micro_gate<4><<<grid,128,0,stream>>>(up,f.gate,x,ids,dst);
    else micro_gate<1><<<grid,32,0,stream>>>(up,f.gate,x,ids,dst);
    check(cudaGetLastError());
    counts.launches++;
    if (checking) {
        check(cudaMemcpyAsync(actual,dst,sizeof(actual),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (int i=0;i<outputs;i++) if (memcmp(reference+i,actual+i,sizeof(float))) {
            std::fprintf(stderr,"Gate mismatch launch=%d row=%d reference=%a actual=%a\n",
                         counts.launches,i,reference[i],actual[i]);
            fail();
        }
        counts.checked+=outputs;
    }
    return cudaSuccess;
}
