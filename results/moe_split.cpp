// Micro's optional single-model CPU/GPU executor, linked only into the
// split client. Uses the stock libraries without modifying them on disk.
#include "moe_split.h"
#include "moe_split_gpu.h"
#include <ggml-cpu.h>
#include <nlohmann/json.hpp>
#include <array>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <unordered_map>

// Exported by b8057, not part of libllama's stable C API.
const std::vector<std::pair<std::string,ggml_tensor *>> &
llama_internal_get_tensor_map(const llama_model *);

namespace {
using Slots=std::array<int,128>;
std::unordered_map<const void *,Slots> banks;
SplitGPU *gpu=nullptr;
bool audit=false;
bool decode=false;
SplitCounts counts{};
ggml_tensor custom;

void project(ggml_tensor *dst,int thread,int threads,void *) {
    auto *weight=dst->src[0],*input=dst->src[1],*ids=dst->src[2];
    const auto &slots=banks.at(weight->data);
    int n=input->ne[2];
    auto *batch=split_batch(gpu);
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot;
    // Private quantization avoids a barrier between the host threads and
    // the CUDA submission. The GPU consumes thread zero's pinned copy.
    alignas(32) static thread_local unsigned char local[128][8*292];
    auto *q=thread==0?batch->input:local;
    int hot=0,scatter[1024],head[128],next[1024];
    std::fill_n(head,128,-1);
    for (int t=0;t<n;t++) {
        auto *x=static_cast<const char *>(input->data)+t*input->nb[2];
        quant(reinterpret_cast<const float *>(x),q[t],2048);
        auto *index=static_cast<const char *>(ids->data)+t*ids->nb[1];
        for (int i=0;i<8;i++) {
            int id=reinterpret_cast<const int32_t *>(index)[i],j=8*t+i;
            if (id<0 || id>=128) std::abort();
            if (slots[id]>=0) {
                if (!thread) {
                    batch->jobs[hot]={slots[id],t};
                    scatter[hot++]=j;
                }
            } else {
                next[j]=head[id];
                head[id]=j;
            }
        }
    }
    if (hot) split_start(gpu,n,hot);
    auto *out=static_cast<float *>(dst->data);
    auto *w=static_cast<const char *>(weight->data);
    // Share each CPU weight tile across all tokens routed to that expert.
    for (int id=0;id<128;id++) {
        if (head[id]<0) continue;
        for (int base=thread*16;base<768;base+=threads*16) {
            const char *tile=w+id*weight->nb[2]+base*880;
            for (int j=head[id];j>=0;j=next[j])
                for (int r=0;r<16;r++)
                    dot(2048,out+j*768+base+r,0,tile+r*880,0,q[j/8],0,1);
        }
    }
    if (thread) return;
    if (hot) {
        auto *result=split_finish(gpu);
        for (int j=0;j<hot;j++)
            memcpy(out+768*scatter[j],result+768*j,768*sizeof(float));
    }
    counts.total+=8*n;
    counts.hot+=hot;
}

// A separate single-thread graph node runs after the worker barrier in audit
// mode. Recompute from the original inputs in router order, including misses.
void verify(ggml_tensor *dst,int thread,int,void *) {
    if (thread) return;
    auto *weight=dst->src[0],*input=dst->src[1],*ids=dst->src[2];
    alignas(32) unsigned char q[8*292];
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot;
    for (int t=0;t<input->ne[2];t++) {
        auto *x=static_cast<const char *>(input->data)+t*input->nb[2];
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(reinterpret_cast<const float *>(x),q,2048);
        for (int k=0;k<8;k++) {
            auto *index=static_cast<const char *>(ids->data)+t*ids->nb[1]+k*ids->nb[0];
            auto *w=static_cast<const char *>(weight->data)+*reinterpret_cast<const int *>(index)*weight->nb[2];
            auto *out=static_cast<const char *>(dst->data)+t*dst->nb[2]+k*dst->nb[1];
            for (int r=0;r<768;r++) {
                float ref;
                dot(2048,&ref,0,w+r*weight->nb[1],0,q,0,1);
                if (memcmp(&ref,out+r*sizeof(float),sizeof(float))) {
                    fprintf(stderr,"Expert projection mismatch: %s t=%d k=%d r=%d\n",weight->name,t,k,r);
                    std::abort();
                }
                counts.checked++;
            }
        }
    }
}

ggml_tensor checker;
bool matches(const ggml_tensor &node) {
    if (node.op!=GGML_OP_MUL_MAT_ID || node.ne[2]<(decode?1:8) || node.ne[2]>128) return false;
    auto *x=node.src[1],*ids=node.src[2];
    return banks.contains(node.src[0]->data) && node.type==GGML_TYPE_F32 &&
        node.ne[0]==768 && node.ne[1]==8 && node.ne[3]==1 && ggml_is_contiguous(&node) &&
        x->type==GGML_TYPE_F32 && x->ne[0]==2048 && x->ne[1]==1 && x->ne[2]==node.ne[2] && x->nb[0]==4 &&
        ids->type==GGML_TYPE_I32 && ids->ne[0]==8 && ids->ne[1]==node.ne[2] && ids->nb[0]==4;
}
}

void split_init(const llama_model *model,bool enable_audit,bool enable_decode) {
    audit=enable_audit;
    decode=enable_decode;
    std::ifstream file("out/moe-profile.json");
    auto profile=nlohmann::json::parse(file);
    if (profile.size()!=26 || ggml_row_size(GGML_TYPE_Q8_K,2048)!=8*292)
        throw std::runtime_error("Unexpected split profile or Q8_K layout");
    auto &tensors=llama_internal_get_tensor_map(model);
    gpu=split_create(26*14*2);
    int slot=0;
    for (int i=0;i<26;i++) for (auto part:{"up","gate"}) {
        std::string name="blk."+std::to_string(i)+".ffn_"+part+"_exps.weight";
        auto it=std::find_if(tensors.begin(),tensors.end(),[&](const auto &v){return v.first==name;});
        if (it==tensors.end()) throw std::runtime_error(name);
        auto *w=it->second;
        if (!ggml_backend_buffer_is_host(w->buffer) || w->type!=GGML_TYPE_Q3_K ||
            w->ne[0]!=2048 || w->ne[1]!=768 || w->ne[2]!=128 || w->nb[1]!=880 ||
            !ggml_is_contiguous(w) || profile[i].size()!=14) throw std::runtime_error(name);
        auto &slots=banks[w->data];
        slots.fill(-1);
        for (int id:profile[i]) {
            if (id<0 || id>=128 || slots[id]!=-1) throw std::runtime_error("Invalid expert id");
            slots[id]=slot;
            split_upload(gpu,slot++,static_cast<const char *>(w->data)+id*w->nb[2]);
        }
    }
    auto *ctx=ggml_init({4096,nullptr,true});
    custom=*ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,nullptr,0,project,GGML_N_TASKS_MAX,nullptr);
    checker=*ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,nullptr,0,verify,1,nullptr);
    ggml_free(ctx);
}

void split_close() {
    split_destroy(gpu);
    gpu=nullptr;
    banks.clear();
}

SplitCounts split_counts() {
    SplitCounts result=counts;
    counts={};
    return result;
}

// Local ELF interposition at the public CPU graph entry. Use a private graph
// view for changed nodes, leaving original graph ownership and storage alone.
extern "C" ggml_status ggml_graph_compute(ggml_cgraph *graph,ggml_cplan *plan) {
    static auto original=reinterpret_cast<decltype(&ggml_graph_compute)>(dlsym(RTLD_NEXT,"ggml_graph_compute"));
    if (!original) std::abort();
    auto **nodes=ggml_graph_nodes(graph);
    int n=ggml_graph_n_nodes(graph);
    if (!gpu || std::none_of(nodes,nodes+n,[](auto *t){return matches(*t);})) return original(graph,plan);
    auto *ctx=ggml_init({ggml_graph_overhead_custom(2*n,false)+1024,nullptr,true});
    auto *view=ggml_new_graph_custom(ctx,2*n,false);
    std::vector<ggml_tensor> ops;
    ops.reserve(2*n);
    for (int i=0;i<n;i++) {
        if (!matches(*nodes[i])) {
            ggml_graph_add_node(view,nodes[i]);
            continue;
        }
        auto add=[&](const ggml_tensor &op) {
            auto &t=ops.emplace_back(*nodes[i]);
            t.op=op.op;
            memcpy(t.op_params,op.op_params,sizeof(t.op_params));
            ggml_graph_add_node(view,&t);
        };
        add(custom);
        if (audit) add(checker);
    }
    auto status=original(view,plan);
    ggml_free(ctx);
    return status;
}
