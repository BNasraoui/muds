// Diagnostic only: request-local graph replay for single-position CUDA
// segments. The scheduler still copies fresh inputs before each launch.
#include "moe_graph.h"
#include "moe_gate.h"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
struct Segment {
    cudaStream_t stream=nullptr;
    cudaGraphExec_t instance=nullptr;
    GateCounts work{};
    std::vector<GraphNode> layout;
};
Segment segments[27];
Segment *observing=nullptr;
ReplayStats stats{};
bool active=false;
int mode=0,comparison=0;
std::vector<unsigned char> baseline;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void observe(ggml_tensor *t,size_t bytes) {
    size_t pos=size_t(stats.compared)*4;
    if (bytes>ggml_nbytes(t) || pos+bytes>512*1024*1024) throw std::runtime_error("Graph audit size");
    if (comparison==1) {
        baseline.resize(pos+bytes);
        ggml_backend_tensor_get(t,baseline.data()+pos,0,bytes);
    } else {
        static unsigned char actual[151936*4];
        if (pos+bytes>baseline.size() || bytes>sizeof(actual)) throw std::runtime_error("Missing eager audit");
        ggml_backend_tensor_get(t,actual,0,bytes);
        if (memcmp(actual,baseline.data()+pos,bytes)) throw std::runtime_error("Graph output drift at "+std::string(t->name));
    }
    stats.compared+=bytes/4;
}
}

void graph_stream(void *stream) {
    if (!observing) return;
    if (!stream || (observing->stream && stream!=observing->stream))
        throw std::runtime_error("Unexpected CUDA submission stream");
    observing->stream=static_cast<cudaStream_t>(stream);
}

void graph_begin(int setting,int compare) {
    if (active || setting<0 || setting>2 || compare<0 || compare>2 || (compare==1 && setting))
        throw std::invalid_argument("Invalid graph mode");
    mode=setting;
    comparison=compare;
    if (compare!=2) baseline.clear();
    active=mode || comparison;
    stats={};
}

ReplayStats graph_end(int steps) {
    active=false;
    for (auto &s:segments) {
        if (s.instance) check(cudaGraphExecDestroy(s.instance));
        s.instance=nullptr;
        s.stream=nullptr;
        s.layout.clear();
    }
    if ((mode || comparison) && stats.eager+stats.captured+stats.replayed!=steps*27)
        throw std::runtime_error("Missing GPU segments");
    if (comparison==2 && size_t(stats.compared)*4!=baseline.size())
        throw std::runtime_error("Graph audit length mismatch");
    return stats;
}

ggml_status graph_submit(ggml_backend_t backend,ggml_cgraph *g,decltype(&ggml_backend_graph_compute_async) original) {
    if (!active || strcmp(ggml_backend_name(backend),"CUDA0")) return original(backend,g);
    auto **v=ggml_graph_nodes(g);
    int n=ggml_graph_n_nodes(g),index=(stats.eager+stats.captured+stats.replayed)%27;
    bool tail=index==26;
    int layer=-1;
    if (n<8 || (tail?strcmp(v[n-1]->name,"result_output")!=0:
            sscanf(v[n-1]->name,"ffn_norm-%d",&layer)!=1 || layer!=index))
        throw std::runtime_error("Unknown GPU segment");
    auto &s=segments[index];
    bool enabled=mode==2 || (mode==1 && !tail);
    bool same=s.stream && int(s.layout.size())==n;
    for (int i=0;same && i<n;i++) same=s.layout[i].matches(*v[i]);
    if (!enabled || !same) {
        if (s.instance) check(cudaGraphExecDestroy(s.instance));
        s.instance=nullptr;
        s.layout.clear();
        if (enabled) {
            for (int i=0;i<n;i++) s.layout.emplace_back(*v[i]);
            observing=&s;
        }
        auto status=original(backend,g);
        observing=nullptr;
        if (status!=GGML_STATUS_SUCCESS) return status;
        stats.eager++;
    } else if (!s.instance) {
        auto before=graph_counts();
        check(cudaStreamBeginCapture(s.stream,cudaStreamCaptureModeRelaxed));
        observing=&s;
        auto status=original(backend,g);
        observing=nullptr;
        cudaGraph_t graph;
        check(cudaStreamEndCapture(s.stream,&graph));
        if (status!=GGML_STATUS_SUCCESS) return status;
        auto after=graph_counts();
        s.work.launches=after.launches-before.launches;
        s.work.tail_launches=after.tail_launches-before.tail_launches;
        s.work.dense_launches=after.dense_launches-before.dense_launches;
        s.work.cta_launches=after.cta_launches-before.cta_launches;
        check(cudaGraphInstantiate(&s.instance,graph,0));
        check(cudaGraphDestroy(graph));
        check(cudaGraphLaunch(s.instance,s.stream));
        stats.captured++;
    } else {
        check(cudaGraphLaunch(s.instance,s.stream));
        graph_add(s.work);
        stats.replayed++;
    }
    if (comparison) {
        ggml_backend_synchronize(backend);
        if (tail) observe(v[n-1],151936*4);
        else {
            observe(v[n-1],2048*4);
            observe(v[n-8],8*4);
            observe(v[n-2],8*4);
        }
    }
    return GGML_STATUS_SUCCESS;
}
