// Compute the CPU backend's Q3_K x Q8_K dot product on Pascal. Each
// eight-lane group keeps the AVX2 partial sums and reduction order intact.
#include "moe_split_gpu.h"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
struct alignas(16) Weight {
    unsigned high[8],low[16];
    unsigned char scale[12];
    __half d;
    unsigned short pad;
};
struct Input {
    float d;
    int q[64];
    short sums[16];
};
static_assert(sizeof(Weight)==112 && sizeof(Input)==292);

__global__ void project(const Weight *weights,const SplitBatch *batch,float *out) {
    int job=blockIdx.y,lane=threadIdx.x%8,row=blockIdx.x*16+threadIdx.x/8;
    SplitJob pick=batch->jobs[job];
    const Weight *w=weights+(pick.slot*768+row)*8;
    const Input *x=reinterpret_cast<const Input *>(batch->input[pick.token]);
    float acc=0;
    #pragma unroll 1
    for (int b=0;b<8;b++) {
        unsigned high=w[b].high[lane];
        int dot=0;
        #pragma unroll
        for (int j=0;j<8;j++) {
            int group=2*j+lane/4;
            int lo=(w[b].scale[group%8]>>(4*(group/8)))&15;
            int hi=(w[b].scale[8+group%4]>>(2*(group/4)))&3;
            int scale=lo+16*hi-32;
            unsigned low=w[b].low[(j/4)*8+lane];
            unsigned q=((low>>(2*(j%4)))&0x03030303u) | (((high>>j)&0x01010101u)<<2);
            // Subtract 4 independently from each byte without a cross-byte borrow.
            int signed_q=int((q+0x7c7c7c7cu)^0x80808080u);
            dot+=scale*__dp4a(signed_q,x[b].q[8*j+lane],0);
        }
        float scale=__fmul_rn(__half2float(w[b].d),x[b].d);
        acc=__fmaf_rn(scale,float(dot),acc);
    }
    for (int offset=4;offset;offset>>=1)
        acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,offset,8));
    if (!lane) out[job*768+row]=acc;
}

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        fprintf(stderr,"MoE split: %s\n",cudaGetErrorString(rc));
        std::abort();
    }
}
}

struct SplitGPU {
    cudaStream_t stream,transfer;
    Weight *weights,*pack=nullptr;
    SplitBatch *host,*device;
    float *result,*staging;
};

SplitGPU *split_create(int slots) {
    auto *g=new SplitGPU;
    check(cudaStreamCreateWithFlags(&g->stream,cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&g->transfer,cudaStreamNonBlocking));
    check(cudaMalloc(&g->weights,size_t(slots)*768*8*sizeof(Weight)));
    check(cudaMallocHost(&g->host,sizeof(SplitBatch)));
    check(cudaMalloc(&g->device,sizeof(SplitBatch)));
    check(cudaMalloc(&g->result,128*8*768*sizeof(float)));
    check(cudaMallocHost(&g->staging,128*8*768*sizeof(float)));
    return g;
}

static void pack(Weight *packed,const void *matrix) {
    for (int i=0;i<768*8;i++) {
        memcpy(packed+i,static_cast<const char *>(matrix)+110*i,110);
        packed[i].pad=0;
    }
}

void split_upload(SplitGPU *g,int slot,const void *matrix) {
    Weight packed[768*8];
    pack(packed,matrix);
    check(cudaMemcpy(g->weights+slot*768*8,packed,sizeof(packed),cudaMemcpyHostToDevice));
}

void split_wait(SplitGPU *g) {
    check(cudaStreamSynchronize(g->transfer));
}

// One pinned staging area. Transfer a bank's predictions while the following
// layers run. The decoder cannot address these slots until split_wait.
void split_prefetch(SplitGPU *g,int first,const void *const *matrices,int count) {
    if (count<=0 || count>8) std::abort();
    if (!g->pack) check(cudaMallocHost(&g->pack,8*768*8*sizeof(Weight)));
    split_wait(g);
    for (int i=0;i<count;i++) pack(g->pack+i*768*8,matrices[i]);
    check(cudaMemcpyAsync(g->weights+first*768*8,g->pack,count*768*8*sizeof(Weight),
                          cudaMemcpyHostToDevice,g->transfer));
}

SplitBatch *split_batch(SplitGPU *g) { return g->host; }
void split_start(SplitGPU *g,int tokens,int jobs) {
    check(cudaMemcpyAsync(g->device,g->host,offsetof(SplitBatch,input)+tokens*sizeof(g->host->input[0]),
                          cudaMemcpyHostToDevice,g->stream));
    project<<<dim3(48,jobs),128,0,g->stream>>>(g->weights,g->device,g->result);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(g->staging,g->result,jobs*768*sizeof(float),cudaMemcpyDeviceToHost,g->stream));
}
const float *split_finish(SplitGPU *g) {
    check(cudaStreamSynchronize(g->stream));
    return g->staging;
}
void split_destroy(SplitGPU *g) {
    split_wait(g);
    if (g->pack) check(cudaFreeHost(g->pack));
    check(cudaStreamDestroy(g->transfer));
    check(cudaStreamDestroy(g->stream));
    check(cudaFree(g->weights));
    check(cudaFree(g->device));
    check(cudaFree(g->result));
    check(cudaFreeHost(g->host));
    check(cudaFreeHost(g->staging));
    delete g;
}
