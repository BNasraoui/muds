// Diagnostic-only LD_PRELOAD probe for the Micro split server. Time host
// API calls without inserting GPU fences. A separate optional diagnostic
// puts events around launches in every 16th decode tail.
#include <cuda_runtime_api.h>
#include <llama.h>
#include <ggml-cpu.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace {
using Clock=std::chrono::steady_clock;
enum Phase { idle, start, gaps, expert, tail, sample };
enum Call { launch, h2d, d2h, other, stream_wait, event_wait, device_wait };
struct Counter { long long calls,bytes,ns; };
// This client has one requesting thread. Only measure calls on that thread.
thread_local Phase phase=idle;
thread_local int layers;
Counter stats[6][7]{};
int steps=0;

template<typename F> F next(const char *name) {
    auto f=reinterpret_cast<F>(dlsym(RTLD_NEXT,name));
    if (!f) std::abort();
    return f;
}

struct Interval {
    cudaEvent_t begin,end;
    const void *fn;
    dim3 grid;
};
struct Total {
    const void *fn;
    dim3 grid;
    long long calls,ns;
    char name[1024];
};
Interval intervals[1024];
Total totals[128];
int samples=0,used=0,kernels=0;
bool sampling=false;

void check(cudaError_t result) {
    if (result!=cudaSuccess) std::abort();
}

void finish_events() {
    auto elapsed=next<decltype(&cudaEventElapsedTime)>("cudaEventElapsedTime");
    auto destroy=next<decltype(&cudaEventDestroy)>("cudaEventDestroy");
    auto name=next<decltype(&cudaFuncGetName)>("cudaFuncGetName");
    auto wait=next<decltype(&cudaEventSynchronize)>("cudaEventSynchronize");
    for (int i=0;i<used;i++) {
        auto &e=intervals[i];
        check(wait(e.end));
        float ms;
        check(elapsed(&ms,e.begin,e.end));
        int j=0;
        for (;j<kernels;j++) {
            auto &k=totals[j];
            if (k.fn==e.fn && k.grid.x==e.grid.x && k.grid.y==e.grid.y && k.grid.z==e.grid.z) break;
        }
        if (j==kernels) {
            if (kernels==128) std::abort();
            auto &k=totals[kernels++];
            k.fn=e.fn;
            k.grid=e.grid;
            const char *symbol;
            check(name(&symbol,k.fn));
            std::snprintf(k.name,sizeof(k.name),"%s",symbol);
        }
        totals[j].calls++;
        totals[j].ns+=static_cast<long long>(ms*1e6+0.5);
        check(destroy(e.begin));
        check(destroy(e.end));
    }
    samples++;
    used=0;
    sampling=false;
}

template<typename F> cudaError_t observe(Call call,size_t bytes,F invoke) {
    if (phase==idle) return invoke();
    auto t=Clock::now();
    auto result=invoke();
    auto &c=stats[phase][call];
    c.ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
    c.calls++;
    c.bytes+=bytes;
    return result;
}

__attribute__((destructor)) void report() {
    if (!steps) return;
    for (int j=0;j<kernels;j++) {
        auto &k=totals[j];
        std::fprintf(stderr,"MICRO_KERNEL %d %lld %lld %ux%ux%u %s\n",
                     samples,k.calls,k.ns,k.grid.x,k.grid.y,k.grid.z,k.name);
    }
    const char *phases[]={"idle","start","gaps","expert","tail","sample"};
    const char *calls[]={"launch","h2d","d2h","other","stream","event","device"};
    for (int p=start;p<=sample;p++) for (int i=launch;i<=device_wait;i++) {
        auto &c=stats[p][i];
        if (c.calls) std::fprintf(stderr,"MICRO_CUDA %d %s %s %lld %lld %lld\n",
                                  steps,phases[p],calls[i],c.calls,c.bytes,c.ns);
    }
}
}

#define ORIGINAL(fn) static auto original=next<decltype(&fn)>(#fn)
extern "C" int32_t llama_decode(llama_context *ctx,llama_batch batch) {
    ORIGINAL(llama_decode);
    phase=batch.n_tokens==1?start:idle;
    layers=0;
    sampling=phase==start && (steps+1)%16==0 && std::getenv("MICRO_KERNEL_PROFILE");
    auto result=original(ctx,batch);
    if (sampling) finish_events();
    if (phase!=idle) {
        if (layers!=26) std::abort();
        steps++;
        phase=sample;
    }
    return result;
}

extern "C" void llama_synchronize(llama_context *ctx) {
    ORIGINAL(llama_synchronize);
    original(ctx);
    if (phase==sample) phase=idle;
}

extern "C" llama_token llama_sampler_sample(llama_sampler *s,llama_context *ctx,int32_t i) {
    ORIGINAL(llama_sampler_sample);
    auto token=original(s,ctx,i);
    phase=idle;
    return token;
}

extern "C" ggml_status ggml_graph_compute(ggml_cgraph *graph,ggml_cplan *plan) {
    ORIGINAL(ggml_graph_compute);
    if (phase==idle) return original(graph,plan);
    static auto nodes=next<decltype(&ggml_graph_nodes)>("ggml_graph_nodes");
    static auto count=next<decltype(&ggml_graph_n_nodes)>("ggml_graph_n_nodes");
    for (int i=0;i<count(graph);i++) if (nodes(graph)[i]->op==GGML_OP_CUSTOM) {
        phase=expert;
        auto result=original(graph,plan);
        phase=++layers==26?tail:gaps;
        return result;
    }
    return original(graph,plan);
}

extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t s) {
    ORIGINAL(cudaLaunchKernel);
    if (sampling && phase==tail) {
        static auto create=next<decltype(&cudaEventCreate)>("cudaEventCreate");
        static auto record=next<decltype(&cudaEventRecord)>("cudaEventRecord");
        if (used==1024) std::abort();
        auto &e=intervals[used++];
        e.fn=fn;
        e.grid=grid;
        check(create(&e.begin));
        check(create(&e.end));
        check(record(e.begin,s));
        auto result=observe(launch,0,[&]{return original(fn,grid,block,args,sm,s);});
        check(record(e.end,s));
        return result;
    }
    return observe(launch,0,[&]{return original(fn,grid,block,args,sm,s);});
}
extern "C" cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t n,cudaMemcpyKind kind,cudaStream_t s) {
    ORIGINAL(cudaMemcpyAsync);
    Call call=kind==cudaMemcpyHostToDevice?h2d:kind==cudaMemcpyDeviceToHost?d2h:other;
    return observe(call,n,[&]{return original(dst,src,n,kind,s);});
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    ORIGINAL(cudaStreamSynchronize);
    return observe(stream_wait,0,[&]{return original(s);});
}
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    ORIGINAL(cudaEventSynchronize);
    return observe(event_wait,0,[&]{return original(e);});
}
extern "C" cudaError_t cudaDeviceSynchronize() {
    ORIGINAL(cudaDeviceSynchronize);
    return observe(device_wait,0,[&]{return original();});
}
