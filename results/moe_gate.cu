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

// b8057 CUDA 12.8 launch ABI. Never interpret an unrelated kernel's
// arguments. The main program also checks the number of calls per step.
constexpr char symbol[]="_Z13mul_mat_vec_qIL9ggml_type11ELi1ELb1ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
constexpr char down_symbol[]="_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj";
struct Fusion { const void *bias; const Q3 *gate; const void *gate_bias; ggml_glu_op op; };
template<class T> T arg(void *p) {
    T x;
    memcpy(&x,p,sizeof(x));
    return x;
}
GateCounts counts{};
int mode=0,tail_mode=0;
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

void gate_begin(int setting,int tail,bool audit) {
    require(setting>=0 && setting<=2,"invalid setting");
    require(tail>=0 && tail<=2,"invalid down setting");
    mode=setting;
    tail_mode=tail;
    checking=audit;
    counts={};
}

GateCounts gate_end(int steps) {
    require(!mode || counts.launches==22*steps,"incomplete GPU gate coverage");
    require(!tail_mode || counts.tail_launches==22*steps,"incomplete GPU down coverage");
    mode=tail_mode=0;
    return counts;
}

extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t stream) {
    using Launch=cudaError_t (*)(const void *,dim3,dim3,void **,size_t,cudaStream_t);
    static auto launch=reinterpret_cast<Launch>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    require(launch!=nullptr,"CUDA dispatch unavailable");
    bool down=grid.x==2048 && tail_mode;
    if ((!down && !(grid.x==768 && mode)) || grid.y!=8 || grid.z!=1 || block.x!=32 || block.y!=4 || block.z!=1 || sm)
        return launch(fn,grid,block,args,sm,stream);
    static const void *matched[2]{};
    if (fn!=matched[down]) {
        const char *name;
        check(cudaFuncGetName(&name,fn));
        if (strcmp(name,down?down_symbol:symbol)) return launch(fn,grid,block,args,sm,stream);
        matched[down]=fn;
    }
    auto weights=arg<const void *>(args[0]);
    auto x=arg<const Q8 *>(args[1]);
    auto ids=arg<const int *>(args[2]);
    auto f=arg<Fusion>(args[3]);
    auto dst=arg<float *>(args[4]);
    require(weights && x && ids && dst && !f.bias && !f.gate_bias &&
            (down?!f.gate:f.gate && f.op==GGML_GLU_OP_SWIGLU) &&
            arg<unsigned>(args[5])==(down?768:2048) && arg<uint3>(args[6]).z==(down?8:1) &&
            arg<unsigned>(args[7])==(down?3:8) && arg<unsigned>(args[11])==6144 &&
            (!down || arg<unsigned>(args[12])==32) && arg<unsigned>(args[13])==grid.x,"unexpected expert layout");
    int outputs=grid.x*8;
    // The split client has one submitting thread. Keep the audit buffers
    // off the hot launch stack, including for pass-through kernels.
    static float reference[2048*8],actual[2048*8];
    if (checking) {
        check(launch(fn,grid,block,args,sm,stream));
        check(cudaMemcpyAsync(reference,dst,outputs*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
    }
    if (down) {
        auto w=static_cast<const Q4 *>(weights);
        if (tail_mode==1) micro_tail<32><<<dim3(512,8),128,0,stream>>>(w,x,ids,dst);
        else micro_tail<16><<<dim3(256,8),128,0,stream>>>(w,x,ids,dst);
    } else {
        auto up=static_cast<const Q3 *>(weights);
        if (mode==1) micro_gate<4><<<grid,128,0,stream>>>(up,f.gate,x,ids,dst);
        else micro_gate<1><<<grid,32,0,stream>>>(up,f.gate,x,ids,dst);
    }
    check(cudaGetLastError());
    int launches=++(down?counts.tail_launches:counts.launches);
    if (checking) {
        check(cudaMemcpyAsync(actual,dst,outputs*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for (int i=0;i<outputs;i++) if (memcmp(reference+i,actual+i,sizeof(float))) {
            std::fprintf(stderr,"%s mismatch launch=%d row=%d reference=%a actual=%a\n",
                         down?"Down":"Gate",launches,i,reference[i],actual[i]);
            fail();
        }
        (down?counts.tail_checked:counts.checked)+=outputs;
    }
    return cudaSuccess;
}
