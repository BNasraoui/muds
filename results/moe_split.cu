// Compute the CPU backend's Q3_K x Q8_K dot product on Pascal. Each
// eight-lane group keeps the AVX2 partial sums and reduction order intact.
#include "moe_split_gpu.h"
#include <cuda_fp16.h>
#ifdef MICRO_WHOLE
#include <math_constants.h>
#endif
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
#ifdef MICRO_WHOLE
#include "moe_whole.cuh"
#endif
#ifdef MICRO_PLANES
#include "moe_planes.cuh"
#else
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
#endif

// Down projections have one activation per selected expert. The on-disk
// K blocks are already 16-byte aligned; keep them packed in the cache.
template<bool five> struct DownWeight {
    __half d,minimum;
    unsigned char scales[12];
    unsigned bits[five?40:32];
};
static_assert(sizeof(DownWeight<false>)==144 && sizeof(DownWeight<true>)==176);

template<bool five>
__global__ void down_project(const DownWeight<five> *weights,const DownJob *batch,float *out) {
    int j=blockIdx.y,lane=threadIdx.x%8,row=blockIdx.x*16+threadIdx.x/8;
    const auto &job=batch[j];
    auto *x=reinterpret_cast<const Input *>(job.input);
    auto *w=weights+(job.slot*2048+row)*3;
    float acc=0,correction=0;
    #pragma unroll 1
    for (int b=0;b<3;b++) {
        auto *s=w[b].scales;
        int dot=0;
        #pragma unroll
        for (int k=0;k<8;k++) {
            int scale=k<4?s[k]&63:(s[k+4]&15)+((s[k-4]>>6)<<4);
            unsigned lo=w[b].bits[(five?8:0)+8*(k/2)+lane];
            unsigned q=(lo>>(4*(k%2)))&0x0f0f0f0fu;
            if (five) q|=((w[b].bits[lane]>>k)&0x01010101u)<<4;
            dot+=scale*__dp4a(int(q),x[b].q[8*k+lane],0);
        }
        acc=__fmaf_rn(__fmul_rn(x[b].d,__half2float(w[b].d)),float(dot),acc);
        int m=lane<4?s[lane+4]&63:(s[lane+4]>>4)+((s[lane]>>6)<<4);
        int sum=m*(x[b].sums[2*lane]+x[b].sums[2*lane+1]);
        // AVX2 Q4_K retains four floating-point corrections. Q5_K
        // reduces the integer sums first and retains just one.
        sum+=__shfl_xor_sync(0xffffffff,sum,1,8);
        if (five) {
            sum+=__shfl_xor_sync(0xffffffff,sum,2,8);
            sum+=__shfl_xor_sync(0xffffffff,sum,4,8);
        }
        correction=__fmaf_rn(__fmul_rn(-x[b].d,__half2float(w[b].minimum)),float(sum),correction);
    }
    for (int offset=4;offset;offset>>=1) {
        acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,offset,8));
        if (!five && offset>1)
            correction=__fadd_rn(correction,__shfl_xor_sync(0xffffffff,correction,offset,8));
    }
    if (!lane) out[j*2048+row]=__fadd_rn(acc,correction);
}

// Strict '>' in vocabulary order keeps the first maximum. A NaN at
// index zero wins the scalar scan; all subsequent NaNs are ignored.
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
constexpr int partitions=128;
template<bool final>
__global__ void greedy(const float *logits,int n,Pick *scratch) {
    __shared__ Pick warps[8];
    Pick empty{-INFINITY,INT_MAX};
    Pick best=empty;
    int t=threadIdx.x;
    if (final) {
        if (t<partitions) best=scratch[t];
    } else {
        for (int i=blockIdx.x*256+t;i<n;i+=partitions*256) {
            best=better(best,{logits[i],i});
        }
    }
    best=warp_best(best);
    if (!(t%32)) warps[t/32]=best;
    __syncthreads();
    if (t<32) {
        best=warp_best(t<8?warps[t]:empty);
        if (!t) {
            if (final && isnan(logits[0])) best.id=0;
            scratch[final?partitions:blockIdx.x]=best;
        }
    }
}

void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        fprintf(stderr,"MoE split: %s\n",cudaGetErrorString(rc));
        std::abort();
    }
}
}

// A decode step admits at most eight gate/up pairs and five down
// matrices. Each destination and source range is 16-byte aligned.
constexpr int refresh_bytes=8*2*768*8*sizeof(Weight)+5*2048*3*176;
struct RefreshMap {
    int4 *dst[13];
    int offset[14];
};
static __global__ void scatter_refresh(RefreshMap map,const int4 *src) {
    int j=blockIdx.y,begin=map.offset[j];
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<map.offset[j+1]-begin;i+=gridDim.x*blockDim.x)
        map.dst[j][i]=src[begin+i];
}

struct SplitGPU {
    SplitBridge *bridge=nullptr;
    cudaStream_t stream,transfer;
    Weight *weights,*pack=nullptr;
    SplitBatch *host,*device;
    float *result,*staging;
    unsigned char *down=nullptr,*upload=nullptr;
    DownBatch *inputs,*jobs;
    cudaStream_t down_transfer;
    cudaEvent_t down_ready,pairs_ready;
    int slots,down_slots,max_jobs,result_bytes,changes=0;
    int4 *pending=nullptr,*incoming=nullptr;
    RefreshMap map{};
#ifdef MICRO_PLANES
    int transpose[8],pairs=0;
#endif
};

int split_result_bytes(const SplitGPU *g) { return g->result_bytes; }

bool split_uses_planes(const SplitGPU *) {
#ifdef MICRO_PLANES
    return true;
#else
    return false;
#endif
}

static void install(SplitGPU *g,int first,int count) {
#ifdef MICRO_PLANES
    install_planes<<<dim3(48,count),128,0,g->transfer>>>(g->weights+first*768*8);
    check(cudaGetLastError());
#endif
}

SplitBridge *split_bridge(SplitGPU *g) {
    if (!g->bridge) check(cudaMallocHost(&g->bridge,sizeof(SplitBridge)));
    return g->bridge;
}

static size_t down_offset(const SplitGPU *g,int layer) {
    int q5=layer<3?layer:3;
    return size_t(g->down_slots)*2048*3*(q5*176+(layer-q5)*144);
}

SplitGPU *split_create(int slots,bool down,int down_slots) {
    if (down_slots<6 || down_slots>128) std::abort();
    auto *g=new SplitGPU;
    g->slots=slots;
    g->down_slots=down_slots;
    g->max_jobs=down_slots<8?128*down_slots:max_down_jobs;
    check(cudaStreamCreateWithFlags(&g->stream,cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&g->transfer,cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&g->pairs_ready,cudaEventDisableTiming));
    check(cudaMalloc(&g->weights,size_t(slots)*768*8*sizeof(Weight)));
    check(cudaMallocHost(&g->host,sizeof(SplitBatch)));
    check(cudaMalloc(&g->device,sizeof(SplitBatch)));
    size_t bytes=(down?g->max_jobs*2048:128*8*768)*sizeof(float);
    // Gate/up and down never run concurrently. Keep all host results,
    // but recycle the same device tile after its stream-ordered copy.
#ifdef MICRO_SMALL_RESULT
    g->result_bytes=128*8*768*sizeof(float);
#else
    g->result_bytes=bytes;
#endif
    check(cudaMalloc(&g->result,g->result_bytes));
    check(cudaMallocHost(&g->staging,bytes));
    if (down) {
        check(cudaStreamCreateWithFlags(&g->down_transfer,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&g->down_ready,cudaEventDisableTiming));
        check(cudaMalloc(&g->down,down_offset(g,26)));
        check(cudaMalloc(&g->jobs,sizeof(DownBatch)));
        check(cudaMallocHost(&g->inputs,sizeof(DownBatch)));
        check(cudaMallocHost(&g->upload,3*2048*3*176));
    }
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
#ifdef MICRO_PLANES
    check(cudaMemcpyAsync(g->weights+slot*768*8,packed,sizeof(packed),cudaMemcpyHostToDevice,g->transfer));
    install(g,slot,1);
    split_wait(g);
#else
    check(cudaMemcpy(g->weights+slot*768*8,packed,sizeof(packed),cudaMemcpyHostToDevice));
#endif
}

void split_wait(SplitGPU *g) {
    check(cudaStreamSynchronize(g->transfer));
}

void refresh_reserve(SplitGPU *g) {
    if (!g->down || g->pending) std::abort();
    check(cudaMallocHost(&g->pending,refresh_bytes));
    check(cudaMalloc(&g->incoming,refresh_bytes));
}

static void *append_refresh(SplitGPU *g,void *dst,int bytes) {
    int j=g->changes;
    if (!g->pending || j>=13 || bytes%16) std::abort();
    auto &map=g->map;
    map.dst[j]=static_cast<int4 *>(dst);
    map.offset[j+1]=map.offset[j]+bytes/16;
    if (map.offset[j+1]>refresh_bytes/16) std::abort();
    g->changes++;
    return g->pending+map.offset[j];
}

void refresh_pair(SplitGPU *g,int first,const void *const *pair) {
    if (first<0 || first+2>g->slots) std::abort();
#ifdef MICRO_PLANES
    if (g->pairs==8) std::abort();
    g->transpose[g->pairs++]=first;
#endif
    auto *dst=static_cast<Weight *>(append_refresh(g,g->weights+first*768*8,2*768*8*sizeof(Weight)));
    pack(dst,pair[0]);
    pack(dst+768*8,pair[1]);
}

void refresh_down(SplitGPU *g,int layer,int slot,const void *matrix) {
    if (layer<0 || layer>=26 || slot<0 || slot>=g->down_slots) std::abort();
    int bytes=2048*3*(layer<3?176:144);
    memcpy(append_refresh(g,g->down+down_offset(g,layer)+slot*bytes,bytes),matrix,bytes);
}

void refresh_commit(SplitGPU *g) {
    if (!g->changes) return;
    int size=g->map.offset[g->changes]*16;
    check(cudaMemcpyAsync(g->incoming,g->pending,size,cudaMemcpyHostToDevice,g->transfer));
    scatter_refresh<<<dim3(128,g->changes),256,0,g->transfer>>>(g->map,g->incoming);
    check(cudaGetLastError());
#ifdef MICRO_PLANES
    for (int i=0;i<g->pairs;i++) install(g,g->transpose[i],2);
    g->pairs=0;
#endif
    split_wait(g);
    g->changes=0;
}

// A single staging area, protected until its previous upload finishes.
// Prompt consumers can depend on the event without stalling CPU misses.
void split_prefetch(SplitGPU *g,int first,const void *const *matrices,int count) {
    if (count<=0 || count>8 || first<0 || first+count>g->slots) std::abort();
    if (!g->pack) check(cudaMallocHost(&g->pack,8*768*8*sizeof(Weight)));
    split_wait(g);
    for (int i=0;i<count;i++) pack(g->pack+i*768*8,matrices[i]);
    check(cudaMemcpyAsync(g->weights+first*768*8,g->pack,count*768*8*sizeof(Weight),
                          cudaMemcpyHostToDevice,g->transfer));
    install(g,first,count);
    check(cudaEventRecord(g->pairs_ready,g->transfer));
}

SplitBatch *split_batch(SplitGPU *g) { return g->host; }
DownBatch *down_batch(SplitGPU *g) { return g->inputs; }

#ifdef MICRO_WHOLE
void whole_inspect(SplitGPU *g,const float *pairs,int count,float *activated) {
    if (count<1 || count>8) std::abort();
    auto stream=g->stream;
    auto *values=g->result+16*768;
    check(cudaMemcpyAsync(g->result,pairs,count*1536*sizeof(float),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(g->device,g->host,24*sizeof(SplitJob),cudaMemcpyHostToDevice,stream));
    whole_pack<<<dim3(3,count),256,0,stream>>>(g->result,g->device,g->jobs->jobs,values);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(g->inputs,g->jobs,count*sizeof(DownJob),cudaMemcpyDeviceToHost,stream));
    check(cudaMemcpyAsync(activated,values,count*768*sizeof(float),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
}
#endif

void down_wait(SplitGPU *g) {
    check(cudaEventSynchronize(g->down_ready));
}

void down_upload(SplitGPU *g,int layer,int first,const void *const *matrices,int count,bool overlap) {
    if (!g->down || layer<0 || layer>=26 || count<1 || count>3 ||
        first<0 || first+count>g->down_slots) std::abort();
    size_t bytes=2048*3*(layer<3?176:144);
    // Reuse pinned storage only after its previous copy has completed.
    // The gate/up staging buffer is independent of this one.
    if (overlap) down_wait(g);
    else split_wait(g);
    for (int i=0;i<count;i++) memcpy(g->upload+i*bytes,matrices[i],bytes);
    auto stream=overlap?g->down_transfer:g->transfer;
    check(cudaMemcpyAsync(g->down+down_offset(g,layer)+first*bytes,g->upload,count*bytes,
                          cudaMemcpyHostToDevice,stream));
    if (overlap) check(cudaEventRecord(g->down_ready,stream));
}

static void submit_down(SplitGPU *g,int layer,int jobs) {
    auto *w=g->down+down_offset(g,layer);
    int capacity=g->result_bytes/(2048*sizeof(float));
    for (int first=0;first<jobs;first+=capacity) {
        int n=jobs-first<capacity?jobs-first:capacity;
        dim3 grid(128,n);
        auto *inputs=g->jobs->jobs+first;
        if (layer<3)
            down_project<true><<<grid,128,0,g->stream>>>(reinterpret_cast<DownWeight<true> *>(w),inputs,g->result);
        else
            down_project<false><<<grid,128,0,g->stream>>>(reinterpret_cast<DownWeight<false> *>(w),inputs,g->result);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(g->staging+first*2048,g->result,n*2048*sizeof(float),cudaMemcpyDeviceToHost,g->stream));
    }
}

void down_start(SplitGPU *g,int layer,int jobs,bool wait_upload) {
    if (jobs<1 || jobs>g->max_jobs || layer<0 || layer>=26) std::abort();
    check(cudaMemcpyAsync(g->jobs,g->inputs,jobs*sizeof(DownJob),cudaMemcpyHostToDevice,g->stream));
    if (wait_upload) check(cudaStreamWaitEvent(g->stream,g->down_ready,0));
    submit_down(g,layer,jobs);
}

static void submit_pairs(SplitGPU *g,int tokens,int jobs,bool wait_upload) {
    check(cudaMemcpyAsync(g->device,g->host,offsetof(SplitBatch,input)+tokens*sizeof(g->host->input[0]),
                          cudaMemcpyHostToDevice,g->stream));
    if (wait_upload) check(cudaStreamWaitEvent(g->stream,g->pairs_ready,0));
#ifdef MICRO_PLANES
    plane_project<4,true><<<dim3(48,jobs),128,0,g->stream>>>(
        reinterpret_cast<const Plane *>(g->weights),g->device,g->result);
#else
    project<<<dim3(48,jobs),128,0,g->stream>>>(g->weights,g->device,g->result);
#endif
    check(cudaGetLastError());
}

#ifdef MICRO_WHOLE
void whole_start(SplitGPU *g,int layer,int count,bool audit) {
    if (!g->down || layer<0 || layer>=26 || count<1 || count>8) std::abort();
    submit_pairs(g,1,2*count,false);
    if (audit) check(cudaMemcpyAsync(g->staging+8*2048,g->result,count*1536*sizeof(float),
                                     cudaMemcpyDeviceToHost,g->stream));
    // Reuse the same result tile for both projections. The consumer
    // packs every activation on this stream before down can overwrite it.
    whole_pack<<<dim3(3,count),256,0,g->stream>>>(g->result,g->device,g->jobs->jobs,nullptr);
    check(cudaGetLastError());
    submit_down(g,layer,count);
}
const float *whole_audit_pairs(SplitGPU *g) { return split_finish(g)+8*2048; }
#endif

void split_start(SplitGPU *g,int tokens,int jobs,bool wait_upload) {
    submit_pairs(g,tokens,jobs,wait_upload);
    check(cudaMemcpyAsync(g->staging,g->result,jobs*768*sizeof(float),cudaMemcpyDeviceToHost,g->stream));
}
const float *split_finish(SplitGPU *g) {
    check(cudaStreamSynchronize(g->stream));
    return g->staging;
}
int split_argmax(SplitGPU *g,const float *logits,int n) {
    // Expert jobs are finished at the output projection. Reuse their
    // device scratch and pinned staging area instead of allocating per step.
    auto *scratch=reinterpret_cast<Pick *>(g->result);
    greedy<false><<<partitions,256,0,g->stream>>>(logits,n,scratch);
    greedy<true><<<1,256,0,g->stream>>>(logits,n,scratch);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(g->staging,&scratch[partitions].id,sizeof(int),cudaMemcpyDeviceToHost,g->stream));
    int id;
    memcpy(&id,split_finish(g),sizeof(id));
    if (id<0 || id>=n) std::abort();
    return id;
}
void split_destroy(SplitGPU *g) {
    split_wait(g);
    if (g->pending) {
        check(cudaFreeHost(g->pending));
        check(cudaFree(g->incoming));
    }
    if (g->bridge) check(cudaFreeHost(g->bridge));
    if (g->down) {
        down_wait(g);
        check(cudaEventDestroy(g->down_ready));
        check(cudaStreamDestroy(g->down_transfer));
        check(cudaFree(g->down));
        check(cudaFree(g->jobs));
        check(cudaFreeHost(g->inputs));
        check(cudaFreeHost(g->upload));
    }
    if (g->pack) check(cudaFreeHost(g->pack));
    check(cudaEventDestroy(g->pairs_ready));
    check(cudaStreamDestroy(g->transfer));
    check(cudaStreamDestroy(g->stream));
    check(cudaFree(g->weights));
    check(cudaFree(g->device));
    check(cudaFree(g->result));
    check(cudaFreeHost(g->host));
    check(cudaFreeHost(g->staging));
    delete g;
}
