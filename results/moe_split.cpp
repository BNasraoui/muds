// Micro's optional single-model CPU/GPU executor, linked only into the
// split client. Uses the stock libraries without modifying them on disk.
#include "moe_split.h"
#include "moe_split_gpu.h"
#ifdef MICRO_SLICE
#include "moe_slice.h"
#ifdef MICRO_FUSED
#include "moe_gate.h"
#endif
static int slice_mode=0,slice_width=0,sliced=0,submissions=0;
int split_submissions() { return submissions; }
int split_slice(int mode,int width) {
    int previous=sliced;
    slice_mode=mode;
    slice_width=width;
    sliced=0;
    submissions=0;
    return previous;
}
#endif
#include "moe_q3.h"
#include "moe_bias.h"
#include "moe_q4.h"
#include "moe_merge.h"
#ifdef MICRO_GRAPH
#include "moe_graph.h"
#endif
#include "moe_neuron.h"
#include "dispatch.h"
#ifdef MICRO_PAGES
#include "moe_gate.h"
#include "moe_pages.h"
#include "moe_wave.h"
size_t relocate_pages(const std::array<void *,3> &,const std::array<bool,128> &,int *);
#endif
#ifdef MICRO_MAP
#include <cuda_runtime_api.h>
#endif
#include <ggml-cpu.h>
#include <ggml-impl.h>
#include <nlohmann/json.hpp>
#include <array>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <future>
#include <unordered_map>
#include <utility>

// Exported by b8057, not part of libllama's stable C API.
const std::vector<std::pair<std::string,ggml_tensor *>> &
llama_internal_get_tensor_map(const llama_model *);

namespace {
using Slots=std::array<int,128>;
struct Bank {
    Slots slots;
    int layer,part;
};
int fixed_slots=26*14*2;
int fixed_pairs=14,fixed_down=3;
#ifdef MICRO_SAMPLES
constexpr int prompt_pairs=3; // leave one 34.125 MiB bank free in the probe
#else
constexpr int prompt_pairs=4;
#endif
#ifdef MICRO_JOINED
int capacity=0;
PromptWave pending_wave;
#ifdef MICRO_WAVE
constexpr int prompt_limit=9;
#else
constexpr int prompt_limit=3;
#endif
#endif
std::unordered_map<const void *,Bank> banks;
struct Forecast {
    Slots slot;
    int next_pair,next_down;
    bool issued;
    std::array<uint32_t,128> scores;
};
std::array<Forecast,26> forecasts;
const ggml_tensor *sources[26][2];
struct DownBank {
    Slots fixed,active;
    const ggml_tensor *weight;
};
std::array<DownBank,26> down_banks;
std::unordered_map<const void *,int> down_layers;
bool down_enabled=false,down_predict=false,overlap=false;
bool reserve=false,predict=false,generating=false;
bool early=false,refresh=false,tail_ready=false;
bool bulk_refresh=false;
std::future<void> updates;
int minimum=0;
int cpu_q3=0,cpu_q4=0;
int tile_rows=16,lead_discount=0;
bool timing=false;
using Timer=std::chrono::steady_clock;
Timer::time_point stamp;
int step_graphs=0;
int64_t tick() {
    auto now=Timer::now();
    auto delta=std::chrono::duration_cast<std::chrono::nanoseconds>(now-stamp).count();
    stamp=now;
    return delta;
}

// Thread zero also submits copies and scatters GPU results. Give it
// less decode work, sharing the remainder in cache-line sized chunks.
int boundary(int rows,int i,int threads) {
    if (!lead_discount || threads==1 || i==0) return i*rows/threads;
    int lead=(rows/threads*(8-lead_discount)/8)/16*16;
    return lead+((rows-lead)/16*(i-1)/(threads-1))*16;
}
SplitGPU *gpu=nullptr;
int vocab_size=0,selected=-1;
bool audit=false;
bool decode=false;
SplitCounts counts{};
SplitCounts draft_counts{};
bool calibrate=false,drafting=false;
int merge_mode=0;
ggml_tensor *pending_down=nullptr,*pending_dst=nullptr;
int bridge_mode=0;
SplitBridge *staging=nullptr;
ggml_tensor *incoming_norm=nullptr,*incoming_ids=nullptr,*incoming_weights=nullptr;
bool bridging() { return bridge_mode==2 || (bridge_mode==1 && generating); }
NeuronMask masks[26][128];
ggml_tensor custom,prepare;

#ifdef MICRO_JOINED
void upload_wave(const PromptWave &wave) {
    wave.each([&](int i,int slot,int count) {
        split_prefetch(gpu,2*(wave.layer*capacity+slot),wave.pairs+2*i,2*count);
        down_upload(gpu,wave.layer,slot,wave.downs+i,count,true);
    });
}
#endif

void forecast(int layer,const ggml_tensor *ids) {
    auto &f=forecasts[layer];
    if (f.issued) return;
    f.issued=true;
    const auto &resident=banks.at(sources[layer][0]->data).slots;
    uint32_t freq[128]{},picks[4]{};
    for (int t=0;t<ids->ne[1];t++) {
        auto *p=static_cast<const char *>(ids->data)+t*ids->nb[1];
        for (int j=0;j<8;j++) {
            int id=reinterpret_cast<const int32_t *>(p)[j];
            if (id<0 || id>=128) std::abort();
            ++freq[id];
        }
    }
    if (refresh) std::copy_n(freq,128,f.scores.begin());
#ifdef MICRO_JOINED
    // Use one ranking, with identical replaceable slots for all three matrices.
    for (int id=0;id<128;id++) if (resident[id]>=0) freq[id]=0;
    if (pending_wave.count) std::abort();
    PromptWave wave{layer,fixed_pairs};
    auto &bank=down_banks[layer];
    int limit=std::min(prompt_limit,capacity-fixed_pairs);
    while (wave.count<limit) {
        unsigned want=std::min(3,limit-wave.count);
        unsigned n=micro_prefetch(freq,128,picks,want);
        if (blood_last_trap_code() || n>want) std::abort();
        for (unsigned k=0;k<n;k++) {
            int id=picks[k],i=wave.count++;
            freq[id]=0;
            f.slot[id]=2*(capacity*layer+fixed_pairs+i);
            bank.active[id]=fixed_pairs+i;
            for (int p=0;p<2;p++) {
                auto *w=sources[layer][p];
                wave.pairs[2*i+p]=static_cast<const char *>(w->data)+id*w->nb[2];
            }
            wave.downs[i]=static_cast<const char *>(bank.weight->data)+id*bank.weight->nb[2];
        }
        if (n<want) break;
    }
    f.next_pair+=wave.count;
    if constexpr (prompt_limit>3) pending_wave=wave;
    else upload_wave(wave);
    counts.uploads+=wave.count;
    counts.down_uploads+=wave.count;
#else
    if (down_predict) {
        auto &bank=down_banks[layer];
        uint32_t scores[128]{};
        for (int id=0;id<128;id++) if (bank.active[id]<0) scores[id]=freq[id];
        unsigned count=micro_prefetch(scores,128,picks,3);
        if (blood_last_trap_code() || count>3) std::abort();
        const void *matrices[3];
        for (unsigned i=0;i<count;i++) {
            bank.active[picks[i]]=std::max(3,fixed_down)+i;
            matrices[i]=static_cast<const char *>(bank.weight->data)+picks[i]*bank.weight->nb[2];
        }
        if (count) down_upload(gpu,layer,std::max(3,fixed_down),matrices,count,overlap);
        counts.down_uploads+=count;
    }
    for (int id=0;id<128;id++) if (resident[id]>=0) freq[id]=0;
    unsigned n=micro_prefetch(freq,128,picks,prompt_pairs);
    if (blood_last_trap_code() || n>prompt_pairs) std::abort();
    if (!n) return;
    const void *matrices[8];
    int first=fixed_slots+2*prompt_pairs*layer;
    for (unsigned i=0;i<n;i++) {
        f.slot[picks[i]]=first+2*i;
        for (int part=0;part<2;part++) {
            auto *w=sources[layer][part];
            matrices[2*i+part]=static_cast<const char *>(w->data)+picks[i]*w->nb[2];
        }
    }
    split_prefetch(gpu,first,matrices,2*n);
    counts.uploads+=n;
#endif
}

void prepare_prompt(ggml_tensor *dst,int thread,int,void *) {
    if (!thread) forecast(banks.at(dst->src[0]->data).layer,dst->src[2]);
}

// Called after all 26 CPU graphs return. Only request-local weights
// can change. The independent CUDA tail does not use these slots.
void refresh_slots() {
    struct Change { int layer,old_id,new_id; bool down; uint32_t gain; };
    std::array<Change,52> options;
    int n=0;
    for (int l=0;l<26;l++) {
        auto &f=forecasts[l];
        if (!f.issued) continue;
        const auto &fixed=banks.at(sources[l][0]->data).slots;
        for (bool down:{false,true}) {
#ifdef MICRO_JOINED
            if (down) continue;
#endif
            uint32_t state[128];
            for (int id=0;id<128;id++) {
                int s=down_banks[l].active[id];
                state[id]=down?(s<0?0:s<fixed_down?1:2):(fixed[id]>=0?1:f.slot[id]>=0?2:0);
            }
#ifdef MICRO_JOINED
            bool vacant=f.next_pair<capacity;
#else
            bool vacant=down?f.next_down<3:f.next_pair<14;
#endif
            int pair=int(micro_admit(f.scores.data(),128,state,128,vacant))-1;
            if (blood_last_trap_code() || pair>=129*128) std::abort();
            if (pair<0) continue;
            int a=pair/128,b=pair%128;
            if ((a==128?!vacant:state[a]!=2) || state[b]) std::abort();
            options[n++]={l,a,b,down,f.scores[b]-(a==128?0:f.scores[a])};
        }
    }
    // Bound uploads per step. Joined mode moves all three matrices together.
    std::stable_sort(options.begin(),options.begin()+n,[](auto a,auto b){return a.gain>b.gain;});
#ifndef MICRO_JOINED
    int pairs=0,downs=0;
#endif
    for (int i=0;i<n;i++) {
        auto [l,a,b,down,gain]=options[i];
#ifdef MICRO_JOINED
        if (i>=12) break;
        auto &f=forecasts[l];
        auto &bank=down_banks[l];
        int slot=a==128?2*(l*capacity+f.next_pair++):std::exchange(f.slot[a],-1);
        int local=joined_down(slot,capacity,l);
        if (local<fixed_pairs || bank.active[b]>=0 ||
            (a!=128 && std::exchange(bank.active[a],-1)!=local)) std::abort();
        const void *matrices[2];
        for (int p=0;p<2;p++) {
            auto *w=sources[l][p];
            matrices[p]=static_cast<const char *>(w->data)+b*w->nb[2];
        }
        auto *w=bank.weight;
        const void *matrix=static_cast<const char *>(w->data)+b*w->nb[2];
        split_prefetch(gpu,slot,matrices,2);
        down_upload(gpu,l,local,&matrix,1,true);
        f.slot[b]=slot;
        bank.active[b]=local;
        counts.pair_changes++;
        counts.down_changes++;
#else
        if (fixed_pairs==14 && i>=8) break;
        if (fixed_pairs!=14 && (down?downs>=5:pairs>=8)) continue;
        auto &f=forecasts[l];
        if (down) {
            downs++;
            auto &bank=down_banks[l];
            auto w=bank.weight;
            const void *matrix=static_cast<const char *>(w->data)+b*w->nb[2];
            int slot=a==128?f.next_down++:std::exchange(bank.active[a],-1);
            if (bulk_refresh) refresh_down(gpu,l,slot,matrix);
            else down_upload(gpu,l,slot,&matrix,1,true);
            bank.active[b]=slot;
            counts.down_changes++;
        } else {
            pairs++;
            const void *matrices[2];
            for (int j=0;j<2;j++) {
                auto w=sources[l][j];
                matrices[j]=static_cast<const char *>(w->data)+b*w->nb[2];
            }
            int slot=a==128?2*(l*14+f.next_pair++):std::exchange(f.slot[a],-1);
            if (bulk_refresh) refresh_pair(gpu,slot,matrices);
            else split_prefetch(gpu,slot,matrices,2);
            f.slot[b]=slot;
            counts.pair_changes++;
        }
#endif
    }
    if (bulk_refresh) refresh_commit(gpu);
    else if (n) {
        split_wait(gpu);
        down_wait(gpu);
    }
}

// Both projections use the same eight IDs and activation. Submit one list
// of up/gate jobs, do cold rows in parallel, then scatter in router order.
void pair_project(ggml_tensor *a,int thread,int threads,void *) {
    ggml_tensor *dst[]={a,a->src[3]};
    const auto &first=banks.at(a->src[0]->data);
    const auto &second=banks.at(dst[1]->src[0]->data);
    auto *ids=static_cast<const int32_t *>(a->src[2]->data);
    int slot[2][8];
    uint32_t ready[8];
    int available=0;
    for (int j=0;j<8;j++) {
        int id=ids[j];
        if (id<0 || id>=128) std::abort();
        if (refresh && !thread) forecasts[first.layer].scores[id]+=6;
        slot[0][j]=first.slots[id];
        slot[1][j]=second.slots[id];
        int base=predict?forecasts[first.layer].slot[id]:-1;
        if (base>=0) {
            slot[0][j]=base+first.part;
            slot[1][j]=base+second.part;
        }
        ready[j]=slot[0][j]>=0;
        available+=ready[j];
    }
    unsigned mask=micro_dispatch(ready,8,minimum);
    if (blood_last_trap_code()) std::abort();
    auto *batch=split_batch(gpu);
    alignas(32) unsigned char local[8*292];
    auto *q=thread?local:batch->input[0];
    auto *x=static_cast<const float *>(a->src[1]->data);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x,q,2048);
    int jobs=0;
    float *scatter[16];
    if (!thread) {
        counts.workers=threads;
        counts.groups[available]++;
        counts.total+=16;
        for (int j=0;j<8;j++) if (mask&(1u<<j)) {
            if (first.slots[ids[j]]<0) counts.predicted+=2;
#ifdef MICRO_JOINED
            // The GPU consumes gate then up; split_init stores up then gate.
            int local=down_banks[first.layer].active[ids[j]];
            if (first.part!=1 || second.part!=0 || slot[0][j]!=slot[1][j]+1 ||
                local<0 || joined_down(slot[1][j],capacity,first.layer)!=local) std::abort();
            batch->jobs[16+jobs/2]={local,0};
#endif
            for (int p=0;p<2;p++) {
                batch->jobs[jobs]={slot[p][j],0};
                scatter[jobs++]=static_cast<float *>(dst[p]->data)+768*j;
            }
        }
        if (jobs) {
#ifdef MICRO_JOINED
            whole_start(gpu,first.layer,jobs/2,audit);
            // Only the audit consumes host gate/up values for resident jobs.
            // The stock CPU GLU still visits their positions.
            if (!audit) for (int j=0;j<jobs;j++) std::fill_n(scatter[j],768,0.f);
#else
            split_start(gpu,1,jobs);
#endif
            counts.hot+=jobs;
            counts.launches++;
        }
        if (cpu_q3>=2) counts.singles+=16-jobs;
    }
    bool use_bias=cpu_q3==7 || cpu_q3==9;
    BiasInput packed;
    if (use_bias) {
        packed.pack(q);
        if (!thread) counts.bias_jobs+=16-jobs;
    }
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot;
    for (int p=0;p<2;p++) {
        auto *w=dst[p]->src[0];
        for (int j=0;j<8;j++) if (!(mask&(1u<<j))) {
            auto *matrix=static_cast<const char *>(w->data)+ids[j]*w->nb[2];
            auto *out=static_cast<float *>(dst[p]->data)+768*j;
            int begin=boundary(768,thread,threads),end=boundary(768,thread+1,threads);
            const auto &neurons=masks[first.layer][ids[j]];
            if (drafting && neurons.seen) {
                if (threads!=4) std::abort();
                if (!thread) counts.pruned_rows+=384;
                for (int r=begin;r<end;r+=2) {
                    int keep=neurons.keep(r);
                    out[keep^1]=0.0f;
                    q3_row<1>(matrix+880*keep,q,out+keep);
                }
            } else if (use_bias) {
                for (int r=begin;r<end;r++) bias_row<1>(matrix+880*r,&packed,out+r);
            } else if (cpu_q3>=2) {
                for (int r=begin;r<end;r++) q3_row<1>(matrix+880*r,q,out+r);
            } else {
                for (int r=begin;r<end;r++) dot(2048,out+r,0,matrix+880*r,0,q,0,1);
            }
        }
    }
#ifdef MICRO_JOINED
    if (jobs && audit) {
        auto *result=whole_audit_pairs(gpu);
#else
    if (jobs) {
        auto *result=split_finish(gpu);
#endif
        for (int j=0;j<jobs;j++) memcpy(scatter[j],result+j*768,768*sizeof(float));
    }
}

void project(ggml_tensor *dst,int thread,int threads,void *) {
    auto *weight=dst->src[0],*input=dst->src[1],*ids=dst->src[2];
    const auto &bank=banks.at(weight->data);
    const auto &slots=bank.slots;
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
            if (refresh && !thread && generating && bank.part==1) forecasts[bank.layer].scores[id]+=6;
            int slot=slots[id];
            if (early && slot<0) {
                int base=forecasts[bank.layer].slot[id];
                if (base>=0) {
                    slot=base+bank.part;
                    if (!thread) counts.early_hits++;
                }
            }
            if (slot>=0) {
                if (!thread) {
                    batch->jobs[hot]={slot,t};
                    scatter[hot++]=j;
                }
            } else {
                next[j]=head[id];
                head[id]=j;
            }
        }
    }
#ifdef MICRO_WAVE
    // Only the lead worker has a nonzero hot count. Stage the new
    // weights concurrently with all four workers' cold gate products.
    std::future<void> submission;
    if (hot && pending_wave.count) {
        if (pending_wave.layer!=bank.layer || bank.part!=1 || generating) std::abort();
        submission=std::async(std::launch::async,[wave=std::exchange(pending_wave,{}),n,hot] {
            upload_wave(wave);
            split_start(gpu,n,hot,true);
        });
    } else
#endif
    if (hot) split_start(gpu,n,hot,early);
    // GPU jobs always use the original signed bytes.
    alignas(32) static thread_local unsigned char shifted[128][8*292];
    static thread_local BiasInput packed[128];
    bool use_bias=cpu_q3>=8;
    if (use_bias) {
        for (int t=0;t<n;t++) packed[t].pack(q[t]);
    } else if (cpu_q3>=5) for (int t=0;t<n;t++) q3_offset(q[t],shifted[t]);
    auto *out=static_cast<float *>(dst->data);
    auto *w=static_cast<const char *>(weight->data);
    // Share each CPU weight tile across all tokens routed to that expert.
    for (int id=0;id<128;id++) {
        if (head[id]<0) continue;
        for (int base=thread*tile_rows;base<768;base+=threads*tile_rows) {
            const char *tile=w+id*weight->nb[2]+base*880;
            int j=head[id];
            if (cpu_q3>=4) {
                while (j>=0 && next[j]>=0) {
                    int k=next[j],l=next[k];
                    if (l<0) break;
                    int m=next[l];
                    // Leave five as 3+2 so a singleton never needs a new unpack.
                    if (cpu_q3==6 && (m<0 || (next[m]>=0 && next[next[m]]<0))) {
                        if (!base) {
                            counts.triples+=3;
                            counts.offset_jobs+=3;
                        }
                        for (int r=0;r<tile_rows;r++)
                            q3_row<3,true>(tile+r*880,shifted[j/8],out+j*768+base+r,
                                          shifted[k/8],out+k*768+base+r,shifted[l/8],out+l*768+base+r);
                        j=m;
                        break;
                    }
                    if (m<0) break;
                    if (!base) counts.quads+=4;
                    auto group=[&]<bool offset>(const unsigned char inputs[][8*292]) {
                        for (int r=0;r<tile_rows;r++)
                            q3_row<4,offset>(tile+r*880,inputs[j/8],out+j*768+base+r,inputs[k/8],out+k*768+base+r,
                                            inputs[l/8],out+l*768+base+r,inputs[m/8],out+m*768+base+r);
                    };
                    if (use_bias) {
                        if (!base) counts.bias_jobs+=4;
                        for (int r=0;r<tile_rows;r++)
                            bias_row<4>(tile+r*880,packed+j/8,out+j*768+base+r,packed+k/8,out+k*768+base+r,
                                        packed+l/8,out+l*768+base+r,packed+m/8,out+m*768+base+r);
                    } else if (cpu_q3>=5) {
                        if (!base) counts.offset_jobs+=4;
                        group.template operator()<true>(shifted);
                    } else group.template operator()<false>(q);
                    j=next[m];
                }
            }
            if (cpu_q3==1 || cpu_q3>=3) {
                while (j>=0 && next[j]>=0) {
                    int k=next[j];
                    if (!base) counts.paired+=2;
                    if (use_bias) {
                        if (!base) counts.bias_jobs+=2;
                        for (int r=0;r<tile_rows;r++)
                            bias_row<2>(tile+r*880,packed+j/8,out+j*768+base+r,packed+k/8,out+k*768+base+r);
                    } else if (cpu_q3>=5) {
                        if (!base) counts.offset_jobs+=2;
                        for (int r=0;r<tile_rows;r++)
                            q3_row<2,true>(tile+r*880,shifted[j/8],out+j*768+base+r,shifted[k/8],out+k*768+base+r);
                    } else for (int r=0;r<tile_rows;r++)
                        q3_row<2>(tile+r*880,q[j/8],out+j*768+base+r,q[k/8],out+k*768+base+r);
                    j=next[k];
                }
            }
            for (;j>=0;j=next[j]) {
                if (use_bias) {
                    if (!base) counts.bias_jobs++;
                    for (int r=0;r<tile_rows;r++)
                        bias_row<1>(tile+r*880,packed+j/8,out+j*768+base+r);
                } else for (int r=0;r<tile_rows;r++)
                    dot(2048,out+j*768+base+r,0,tile+r*880,0,q[j/8],0,1);
            }
        }
    }
    if (thread) return;
    if (hot) {
#ifdef MICRO_WAVE
        if (submission.valid()) submission.get();
#endif
        auto *result=split_finish(gpu);
        for (int j=0;j<hot;j++)
            memcpy(out+768*scatter[j],result+768*j,768*sizeof(float));
    }
    counts.total+=8*n;
    counts.workers=threads;
    counts.hot+=hot;
    counts.launches+=hot!=0;
    if (predict && !early && !generating && bank.part==0) forecast(bank.layer,ids);
}

template<int N>
int q4_tile(int k,const int *next,const unsigned char q[][3*292],float *out,
            const char *matrix,int base,int end) {
    const unsigned char *inputs[N];
    float *outputs[N];
    for (int i=0;i<N;i++) {
        inputs[i]=q[k/8];
        outputs[i]=out+2048*k;
        k=next[k];
    }
    if (!base) {
        if constexpr (N==3) counts.q4_triples+=3;
        else counts.q4[N/2]+=N;
    }
    for (int r=base;r<end;r++) q4_row<N>(matrix+r*432,inputs,outputs,r);
    return k;
}

// Down jobs each have their own activation. Group misses by expert to
// reuse each CPU tile across tokens during prompt processing.
void down_project(ggml_tensor *dst,int thread,int threads,void *) {
    auto *w=dst->src[0],*input=dst->src[1],*ids=dst->src[2];
    int layer=down_layers.at(w->data);
    const auto &slots=down_banks[layer].active;
    auto *batch=down_batch(gpu);
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    auto dot=ggml_get_type_traits_cpu(w->type)->vec_dot;
    auto *out=static_cast<float *>(dst->data);
    int head[128],next[128*8],scatter[max_down_jobs],hot=0;
    std::fill_n(head,128,-1);
    int n=input->ne[2];
    for (int t=0;t<n;t++) {
        auto *index=static_cast<const char *>(ids->data)+t*ids->nb[1];
        for (int j=0;j<8;j++) {
            int id=reinterpret_cast<const int32_t *>(index)[j],k=8*t+j;
            if (id<0 || id>=128) std::abort();
            if (!thread && calibrate && !generating)
                masks[layer][id].observe(static_cast<const float *>(input->data)+768*k);
            if (slots[id]<0) {
                next[k]=head[id];
                head[id]=k;
            } else if (!thread) {
                if (hot>=max_down_jobs) std::abort();
                auto &job=batch->jobs[hot];
                job.slot=slots[id];
                counts.down_predicted+=job.slot>=fixed_down;
#ifdef MICRO_JOINED
                if (!generating || n>1)
#endif
                    quant(static_cast<const float *>(input->data)+768*k,job.input,768);
                scatter[hot++]=k;
            }
        }
    }
    if (hot
#ifdef MICRO_JOINED
        && (!generating || n>1)
#endif
    ) {
        if (!generating && down_predict && !overlap) split_wait(gpu);
        down_start(gpu,layer,hot,!generating && overlap);
    }
    // Each worker needs at most one activation per token for one expert.
    alignas(32) unsigned char q[128][3*292];
    for (int id=0;id<128;id++) {
        if (head[id]<0) continue;
        auto *matrix=static_cast<const char *>(w->data)+id*w->nb[2];
        for (int k=head[id];k>=0;k=next[k])
            quant(static_cast<const float *>(input->data)+768*k,q[k/8],768);
        int begin=generating?boundary(2048,thread,threads):thread*2048/threads;
        int limit=generating?boundary(2048,thread+1,threads):(thread+1)*2048/threads;
        for (int base=begin;base<limit;base+=tile_rows) {
            int end=std::min(base+tile_rows,limit);
            if (cpu_q4 && layer>=3) {
                int k=head[id];
                    if (cpu_q4>=4) {
                        while (k>=0 && next[k]>=0 && next[next[k]]>=0) {
                            int fourth=next[next[next[k]]];
                            if (cpu_q4==5 && (fourth<0 || (next[fourth]>=0 && next[next[fourth]]<0))) {
                                k=q4_tile<3>(k,next,q,out,matrix,base,end);
                                break;
                            }
                            if (fourth<0) break;
                            k=q4_tile<4>(k,next,q,out,matrix,base,end);
                        }
                }
                if (cpu_q4>=2) {
                    while (k>=0 && next[k]>=0) k=q4_tile<2>(k,next,q,out,matrix,base,end);
                }
                while (k>=0) k=q4_tile<1>(k,next,q,out,matrix,base,end);
                continue;
            }
            for (int k=head[id];k>=0;k=next[k])
                for (int r=base;r<end;r++)
                    dot(768,out+k*2048+r,0,matrix+r*w->nb[1],0,q[k/8],0,1);
        }
    }
    if (thread) return;
    if (hot) {
        auto *result=split_finish(gpu);
        for (int j=0;j<hot;j++) memcpy(out+scatter[j]*2048,result+j*2048,2048*sizeof(float));
    }
    counts.down_launches+=hot!=0;
    counts.down_hot+=hot;
    counts.down_total+=8*n;
    if (refresh && generating && layer==25) tail_ready=true;
}

// Count aligned groups of exact zeros in the already quantized down input.
// Q8_K stores one float scale, 256 signed bytes, then 16 partial sums.
void observe_zeros(const unsigned char *q) {
    for (int b=0;b<3;b++) {
        auto *values=q+b*292+4;
        int nonzero=0;
        for (int j=0;j<256;j+=32) {
            int mask=_mm256_movemask_epi8(_mm256_cmpeq_epi8(micro_q3::load(values+j),_mm256_setzero_si256()));
            counts.zero_tiles[0]+=__builtin_popcount(unsigned(mask));
            for (int k=0;k<32;k+=4) counts.zero_tiles[1]+=((unsigned(mask)>>k)&15)==15;
            counts.zero_tiles[2]+=mask==-1;
            nonzero+=mask!=-1;
        }
        counts.zero_tiles[3]+=!nonzero;
    }
}

// A separate single-thread graph node runs after the worker barrier in audit
// mode. Recompute from the original inputs in router order, including misses.
void verify(ggml_tensor *dst,int thread,int,void *) {
    if (thread) return;
    auto *weight=dst->src[0],*input=dst->src[1],*ids=dst->src[2];
    alignas(32) unsigned char q[8*292];
    auto dot=ggml_get_type_traits_cpu(weight->type)->vec_dot;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    bool down=weight->ne[0]==768;
    for (int t=0;t<input->ne[2];t++) {
        auto *x=static_cast<const char *>(input->data)+t*input->nb[2];
        if (!down) quant(reinterpret_cast<const float *>(x),q,2048);
        for (int k=0;k<8;k++) {
            auto *index=static_cast<const char *>(ids->data)+t*ids->nb[1]+k*ids->nb[0];
            auto *w=static_cast<const char *>(weight->data)+*reinterpret_cast<const int *>(index)*weight->nb[2];
            auto *out=static_cast<const char *>(dst->data)+t*dst->nb[2]+k*dst->nb[1];
            if (down) quant(reinterpret_cast<const float *>(x+k*input->nb[1]),q,768);
            if (down && cpu_q3) observe_zeros(q);
            for (int r=0;r<dst->ne[0];r++) {
                float ref;
                dot(weight->ne[0],&ref,0,w+r*weight->nb[1],0,q,0,1);
                if (memcmp(&ref,out+r*sizeof(float),sizeof(float))) {
                    fprintf(stderr,"Expert projection mismatch: %s t=%d k=%d r=%d\n",weight->name,t,k,r);
                    std::abort();
                }
                if (down) counts.down_checked++;
                else counts.checked++;
            }
        }
    }
}

ggml_tensor checker,paired,down_op;
bool matches(const ggml_tensor &node) {
    if (node.op!=GGML_OP_MUL_MAT_ID || node.ne[2]<(decode || (generating && minimum)?1:8) || node.ne[2]>128) return false;
    auto *x=node.src[1],*ids=node.src[2];
    if (down_enabled && down_layers.contains(node.src[0]->data)) {
        if (node.type!=GGML_TYPE_F32 || node.ne[0]!=2048 || node.ne[1]!=8 || node.ne[3]!=1 ||
            !ggml_is_contiguous(&node) || x->type!=GGML_TYPE_F32 || x->ne[0]!=768 ||
            x->ne[1]!=8 || x->ne[2]!=node.ne[2] || !ggml_is_contiguous(x) ||
            ids->type!=GGML_TYPE_I32 || ids->ne[0]!=8 || ids->ne[1]!=node.ne[2] || ids->nb[0]!=4)
            std::abort();
        return true;
    }
    return banks.contains(node.src[0]->data) && node.type==GGML_TYPE_F32 &&
        node.ne[0]==768 && node.ne[1]==8 && node.ne[3]==1 && ggml_is_contiguous(&node) &&
        x->type==GGML_TYPE_F32 && x->ne[0]==2048 && x->ne[1]==1 && x->ne[2]==node.ne[2] && x->nb[0]==4 &&
        ids->type==GGML_TYPE_I32 && ids->ne[0]==8 && ids->ne[1]==node.ne[2] && ids->nb[0]==4;
}

bool partners(const ggml_tensor *a,const ggml_tensor *b) {
    if (!matches(*b) || a->src[1]!=b->src[1] || a->src[2]!=b->src[2]) return false;
    auto &left=banks.at(a->src[0]->data);
    auto &right=banks.at(b->src[0]->data);
    return left.layer==right.layer && left.part!=right.part;
}
}

int split_fixed_pairs() { return fixed_pairs; }
int split_fixed_down() { return fixed_down; }
#ifdef MICRO_JOINED
int split_capacity() { return capacity; }
#endif

#ifdef MICRO_PAGES
static int map_pages(const llama_model *model,const nlohmann::json &cold) {
    const auto &tensors=llama_internal_get_tensor_map(model);
    std::array<std::array<bool,128>,22> mask{};
    for (const auto &entry:cold) {
        int l=entry.at(0),id=entry.at(1);
        if (l<26 || l>=48 || id<0 || id>=128 || mask[l-26][id]) throw std::runtime_error("Invalid cold expert");
        mask[l-26][id]=true;
    }
    int slots[22*128];
    size_t bytes=0;
    for (int l=26;l<48;l++) {
        std::array<void *,3> data{};
        int i=0;
        for (std::string part:{"up","gate","down"}) {
            auto name="blk."+std::to_string(l)+".ffn_"+part+"_exps.weight";
            auto it=std::find_if(tensors.begin(),tensors.end(),[&](const auto &v){return v.first==name;});
            if (it==tensors.end()) throw std::runtime_error(name);
            auto w=it->second;
            if (w->ne[2]!=128 || !ggml_is_contiguous(w) || w->nb[2]!=(part=="down"?2048*432:768*880))
                throw std::runtime_error("Unexpected expert layout");
            data[i++]=w->data;
        }
        bytes+=relocate_pages(data,mask[l-26],slots+128*(l-26));
    }
    pages_start(slots);
#ifdef MICRO_JOINED
    capacity=joined_slots(bytes);
    if (capacity<15 || capacity>128) throw std::runtime_error("Invalid whole-expert capacity");
    fixed_down=12;
    fprintf(stderr,"MICRO_JOINED %zu cold, %zu host bytes, %d slots\n",cold.size(),bytes,capacity);
    return fixed_down;
#else
    size_t down_bytes=size_t(fixed_down-3)*2048*(3*528+23*432);
    if (bytes<down_bytes) throw std::invalid_argument("Insufficient pages for extra downs");
    int extra=(bytes-down_bytes)/(26*2*768*896);
    fprintf(stderr,"MICRO_PAGES %zu cold, %zu host bytes, %d extra pairs\n",cold.size(),bytes,extra);
    return 14+extra;
#endif
}
#elif defined(MICRO_MAP)
static void map_cold(const llama_model *model,const nlohmann::json &cold) {
    const auto &tensors=llama_internal_get_tensor_map(model);
    auto check=[](cudaError_t status) {
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    size_t before,after,total,preferred=0;
    check(cudaMemGetInfo(&before,&total));
    bool seen[48][128]{};
    for (const auto &entry:cold) {
        int l=entry.at(0),id=entry.at(1);
        if (l<26 || l>=48 || id<0 || id>=128 || seen[l][id]) throw std::runtime_error("Invalid cold expert");
        seen[l][id]=true;
        for (std::string part:{"up","gate","down"}) {
            auto name="blk."+std::to_string(l)+".ffn_"+part+"_exps.weight";
            auto it=std::find_if(tensors.begin(),tensors.end(),[&](const auto &v){return v.first==name;});
            if (it==tensors.end()) throw std::runtime_error(name);
            auto w=it->second;
            if (w->ne[2]!=128 || !ggml_is_contiguous(w) || w->nb[2]!=(part=="down"?2048*432:768*880))
                throw std::runtime_error("Unexpected mapped expert layout");
            // Only migrate complete pages interior to this expert.
            auto start=reinterpret_cast<uintptr_t>(w->data)+id*w->nb[2];
            auto lo=(start+4095)&~uintptr_t(4095),hi=(start+w->nb[2])&~uintptr_t(4095);
            auto ptr=reinterpret_cast<void *>(lo);
            cudaPointerAttributes attr{};
            check(cudaPointerGetAttributes(&attr,ptr));
            if (attr.type!=cudaMemoryTypeManaged) throw std::runtime_error("Expected CUDA managed weights");
            check(cudaMemAdvise(ptr,hi-lo,cudaMemAdviseSetPreferredLocation,cudaCpuDeviceId));
            check(cudaMemAdvise(ptr,hi-lo,cudaMemAdviseSetAccessedBy,0));
            check(cudaMemPrefetchAsync(ptr,hi-lo,cudaCpuDeviceId));
            int location;
            check(cudaMemRangeGetAttribute(&location,sizeof(location),cudaMemRangeAttributePreferredLocation,ptr,hi-lo));
            if (location!=cudaCpuDeviceId) throw std::runtime_error("Unexpected managed placement");
            preferred+=hi-lo;
        }
    }
    check(cudaDeviceSynchronize());
    check(cudaMemGetInfo(&after,&total));
    fprintf(stderr,"MICRO_MAP %zu cold, %zu bytes CPU preferred, %zu free before, %zu after\n",
            cold.size(),preferred,before,after);
    // cudaMemGetInfo includes the driver's retained managed allocations.
    // This is a requested placement, not a guarantee of physical residency.
    if (after+preferred<size_t(fixed_slots+26*8)*768*896+184*1024*1024)
        throw std::runtime_error("Insufficient headroom for mapped profile");
}
#endif

void split_init(const llama_model *model,bool enable_audit,bool enable_decode,bool enable_reserve,bool down,int elastic) {
    bulk_refresh=elastic==3;
    fixed_pairs=elastic==0?14:elastic==2?4:8;
    fixed_down=elastic==0?3:elastic==2?0:1;
    if (elastic && (!enable_reserve || !down)) throw std::invalid_argument("Elastic slots require prefetch and down");
    audit=enable_audit;
    decode=enable_decode;
    reserve=enable_reserve;
    std::ifstream file("out/moe-profile.json");
    auto profile=nlohmann::json::parse(file);
    int stride=14;
#ifdef MICRO_MAP
    if (auto path=std::getenv("MOE_MAP")) {
        if (elastic || !down || !enable_reserve) throw std::invalid_argument("Map requires fixed overlap");
        std::ifstream input(path);
        auto plan=nlohmann::json::parse(input);
        profile=plan.at("pairs");
        stride=profile.at(0).size();
        if (stride<14 || stride>124 || plan.at("cold").size()*2236416/(26*2*768*896)!=size_t(stride-14))
            throw std::invalid_argument("Invalid pair budget");
#ifdef MICRO_PAGES
        if (auto option=std::getenv("MOE_EXTRA_DOWN")) {
            char *end;
            long extra=std::strtol(option,&end,10);
            if (end==option || *end || extra<0 || extra>11) throw std::invalid_argument("Invalid down budget");
            fixed_down+=int(extra);
        }
        stride=map_pages(model,plan.at("cold"));
        for (auto &bank:profile) {
            if (bank.size()<size_t(stride)) throw std::invalid_argument("Short placement plan");
            bank.erase(bank.begin()+stride,bank.end());
        }
#endif
        fixed_pairs=stride;
        fixed_slots=26*stride*2;
#ifndef MICRO_PAGES
        map_cold(model,plan.at("cold"));
#endif
    }
#endif
    if (profile.size()!=26 || ggml_row_size(GGML_TYPE_Q8_K,2048)!=8*292)
        throw std::runtime_error("Unexpected split profile or Q8_K layout");
    auto &tensors=llama_internal_get_tensor_map(model);
#ifdef MICRO_JOINED
    if (!capacity || std::getenv("MOE_EXTRA_DOWN")) throw std::invalid_argument("Expected whole-expert map");
    gpu=split_create(26*2*capacity,true,capacity);
#else
    gpu=split_create(fixed_slots+(reserve?26*2*prompt_pairs:0),down,std::max(3,fixed_down)+3);
#endif
    if (bulk_refresh) refresh_reserve(gpu);
    for (int i=0;i<26;i++) for (auto part:{"up","gate"}) {
        std::string name="blk."+std::to_string(i)+".ffn_"+part+"_exps.weight";
        auto it=std::find_if(tensors.begin(),tensors.end(),[&](const auto &v){return v.first==name;});
        if (it==tensors.end()) throw std::runtime_error(name);
        auto *w=it->second;
        if (!ggml_backend_buffer_is_host(w->buffer) || w->type!=GGML_TYPE_Q3_K ||
            w->ne[0]!=2048 || w->ne[1]!=768 || w->ne[2]!=128 || w->nb[1]!=880 ||
            !ggml_is_contiguous(w) || profile[i].size()!=size_t(stride)) throw std::runtime_error(name);
        auto &bank=banks[w->data];
        bank.layer=i;
        bank.part=part[0]=='u'?0:1;
        sources[i][bank.part]=w;
        auto &slots=bank.slots;
        slots.fill(-1);
        for (int j=0;j<fixed_pairs;j++) {
            int id=profile[i][j];
            if (id<0 || id>=128 || slots[id]!=-1) throw std::runtime_error("Invalid expert id");
#ifdef MICRO_JOINED
            int slot=2*(capacity*i+j)+bank.part;
#else
            int slot=2*(stride*i+j)+bank.part;
#endif
            slots[id]=slot;
            split_upload(gpu,slot,static_cast<const char *>(w->data)+id*w->nb[2]);
        }
    }
    if (down) {
        for (int i=0;i<26;i++) {
            std::string name="blk."+std::to_string(i)+".ffn_down_exps.weight";
            auto it=std::find_if(tensors.begin(),tensors.end(),[&](const auto &v){return v.first==name;});
            if (it==tensors.end()) throw std::runtime_error(name);
            auto *w=it->second;
            if (!ggml_backend_buffer_is_host(w->buffer) || w->type!=(i<3?GGML_TYPE_Q5_K:GGML_TYPE_Q4_K) ||
                w->ne[0]!=768 || w->ne[1]!=2048 || w->ne[2]!=128 || w->nb[1]!=(i<3?528:432) ||
                !ggml_is_contiguous(w)) throw std::runtime_error(name);
            auto &bank=down_banks[i];
            bank.weight=w;
            bank.fixed.fill(-1);
            down_layers[w->data]=i;
            const void *matrices[14];
            for (int j=0;j<fixed_down;j++) {
                int id=profile[i][j];
                bank.fixed[id]=j;
                matrices[j]=static_cast<const char *>(w->data)+id*w->nb[2];
            }
            for (int j=0;j<fixed_down;j+=3) down_upload(gpu,i,j,matrices+j,std::min(3,fixed_down-j));
        }
        split_wait(gpu);
    }
    auto *ctx=ggml_init({8192,nullptr,true});
    down_op=*ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,nullptr,0,down_project,GGML_N_TASKS_MAX,nullptr);
    custom=*ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,nullptr,0,project,GGML_N_TASKS_MAX,nullptr);
    prepare=*ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,nullptr,0,prepare_prompt,1,nullptr);
    checker=*ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,nullptr,0,verify,1,nullptr);
    paired=*ggml_custom_4d(ctx,GGML_TYPE_F32,1,1,1,1,nullptr,0,pair_project,GGML_N_TASKS_MAX,nullptr);
    ggml_free(ctx);
}

void split_execution(int tile,int balance,bool timeline,int q4) {
    if ((tile!=8 && tile!=16 && tile!=32) || balance<0 || balance>2)
        throw std::invalid_argument("Invalid tile or lead discount");
    tile_rows=tile;
    lead_discount=balance;
    timing=timeline;
    if (q4!=0 && q4!=1 && q4!=2 && q4!=4 && q4!=5) throw std::invalid_argument("Invalid AVX2 down policy");
    cpu_q4=q4;
}

void split_greedy(int vocab) {
    vocab_size=vocab;
    selected=-1;
}

void split_merge(int mode,int bridge) {
    if (mode<0 || mode>2 || pending_down || bridge<0 || bridge>mode || incoming_weights)
        throw std::invalid_argument("Invalid CPU merge or pinned bridge state");
    merge_mode=mode;
    bridge_mode=bridge;
    staging=bridge?split_bridge(gpu):nullptr;
}

// Queue downloads on the producer stream before the scheduler waits on
// it for the first CPU input. The top-k tensor is an eight-column view
// with a full 128-column stride between prompt positions.
static void queue_inputs(ggml_backend_t backend,ggml_cgraph *graph) {
    int n=ggml_graph_n_nodes(graph);
    if (n<8 || strcmp(ggml_backend_name(backend),"CUDA0")) return;
    auto **v=ggml_graph_nodes(graph);
    auto *norm=v[n-1],*w=v[n-2],*ids=v[n-8];
    if (strncmp(norm->name,"ffn_norm-",9)) return;
    int tokens=norm->ne[2];
    if (incoming_weights || tokens<1 || tokens>128 || norm->type!=GGML_TYPE_F32 || norm->ne[0]!=2048 ||
            ggml_nbytes(norm)!=tokens*2048*sizeof(float) || !ggml_is_contiguous(norm) ||
            ids->type!=GGML_TYPE_I32 || ids->ne[0]!=8 || ids->ne[1]!=tokens || ids->nb[0]!=4 ||
            ggml_nbytes(ids)>sizeof(staging->ids) || w->type!=GGML_TYPE_F32 || ggml_nelements(w)!=8*tokens ||
            !ggml_is_contiguous(w) || v[n-7]->op!=GGML_OP_GET_ROWS || v[n-7]->src[1]!=ids)
        throw std::runtime_error("Unexpected CUDA router boundary");
    incoming_norm=norm;
    incoming_ids=ids;
    incoming_weights=w;
    ggml_backend_tensor_get_async(backend,norm,staging->norm,0,ggml_nbytes(norm));
    ggml_backend_tensor_get_async(backend,ids,staging->ids,0,ggml_nbytes(ids));
    ggml_backend_tensor_get_async(backend,w,staging->weights,0,ggml_nbytes(w));
}

// The b8057 scheduler has synchronized both backends here. Delay the
// down copy until the next GPU graph supplies the learned routing weights.
extern "C" void ggml_backend_tensor_copy(ggml_tensor *src,ggml_tensor *dst) {
    static auto original=reinterpret_cast<decltype(&ggml_backend_tensor_copy)>(
        dlsym(RTLD_NEXT,"ggml_backend_tensor_copy"));
    if (!original) std::abort();
    if (src==incoming_norm || src==incoming_ids) {
        bool norm=src==incoming_norm;
        if (!ggml_backend_buffer_is_host(dst->buffer) || ggml_nbytes(dst)!=ggml_nbytes(src))
            throw std::runtime_error("Unexpected CPU input destination");
        const void *data=norm?static_cast<void *>(staging->norm):static_cast<void *>(staging->ids);
        if (audit) {
            original(src,dst);
            if (memcmp(dst->data,data,ggml_nbytes(src))) throw std::runtime_error("Pinned input mismatch");
            counts.bridge_checked+=ggml_nelements(src);
        }
        memcpy(dst->data,data,ggml_nbytes(src));
        (norm?incoming_norm:incoming_ids)=nullptr;
        return;
    }
    if (gpu && (merge_mode==2 || (merge_mode==1 && generating)) &&
            src->op==GGML_OP_MUL_MAT_ID && down_layers.contains(src->src[0]->data)) {
        if (pending_down || !ggml_backend_buffer_is_host(src->buffer) || ggml_backend_buffer_is_host(dst->buffer)
                || src->type!=GGML_TYPE_F32 || src->ne[0]!=2048 || src->ne[1]!=8 || src->ne[3]!=1
                || src->ne[2]<1 || src->ne[2]>128 || !ggml_is_contiguous(src))
            throw std::runtime_error("Unexpected down handoff");
        pending_down=src;
        pending_dst=dst;
        if (!audit) return;
    }
    original(src,dst);
}

extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend,ggml_cgraph *graph) {
    static auto original=reinterpret_cast<decltype(&ggml_backend_graph_compute_async)>(
        dlsym(RTLD_NEXT,"ggml_backend_graph_compute_async"));
    if (!original) std::abort();
    auto submit=[&](ggml_cgraph *g) {
#ifdef MICRO_GRAPH
        auto status=graph_submit(backend,g,original);
#else
#ifdef MICRO_SLICE
        if (slice_mode && !strcmp(ggml_backend_name(backend),"CUDA0")) {
            // Only change submission granularity. The original consumer
            // reads the same complete destination on the producer stream.
            int begin=0;
            for (int i=0;i<g->n_nodes;i++) {
                auto *op=g->nodes[i];
#ifdef MICRO_FUSED
                if (slice_mode==3 && slice_width>=4 && i+3<g->n_nodes &&
                    op->op==GGML_OP_MUL_MAT_ID && g->nodes[i+1]->op==GGML_OP_MUL_MAT_ID &&
                    g->nodes[i+2]->op==GGML_OP_GLU && ggml_get_glu_op(g->nodes[i+2])==GGML_GLU_OP_SWIGLU &&
                    g->nodes[i+3]->op==GGML_OP_MUL_MAT_ID) {
                    auto *glu=g->nodes[i+2],*dn=g->nodes[i+3];
                    auto *gate=glu->src[0],*up=glu->src[1];
                    if (((gate==op && up==g->nodes[i+1]) || (up==op && gate==g->nodes[i+1])) &&
                        up->src[0]->type==GGML_TYPE_Q3_K && gate->src[0]->type==GGML_TYPE_Q3_K &&
                        dn->src[0]->type==GGML_TYPE_Q4_K && up->src[1]==gate->src[1] &&
                        up->src[2]==gate->src[2] && up->src[2]==dn->src[2] && dn->src[1]==glu &&
                        up->src[1]->type==GGML_TYPE_F32 && ggml_is_contiguous(up->src[1]) &&
                        up->src[1]->ne[0]==2048 && up->src[1]->ne[1]==1 && up->src[1]->ne[2]==slice_width &&
                        up->src[2]->type==GGML_TYPE_I32 && up->src[2]->ne[0]==8 &&
                        up->src[2]->ne[1]==slice_width && up->src[2]->nb[0]==4 && !(up->src[2]->nb[1]%4) &&
                        glu->type==GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
                        glu->ne[0]==768 && glu->ne[1]==8 && glu->ne[2]==slice_width &&
                        dn->type==GGML_TYPE_F32 && ggml_is_contiguous(dn) &&
                        dn->ne[0]==2048 && dn->ne[1]==8 && dn->ne[2]==slice_width) {
                        if (begin<i) {
                            auto prefix=ggml_graph_view(g,begin,i);
                            auto rc=original(backend,&prefix);
                            if (rc!=GGML_STATUS_SUCCESS) return rc;
                        }
                        moe_fused_run(up->src[0]->data,gate->src[0]->data,dn->src[0]->data,
                                      static_cast<const float *>(up->src[1]->data),
                                      static_cast<const int *>(up->src[2]->data),
                                      slice_width,int(up->src[2]->nb[1]/4),
                                      static_cast<float *>(glu->data),
                                      static_cast<float *>(dn->data));
                        sliced+=3*slice_width;
                        submissions++;
                        i+=3;
                        begin=i+1;
                        continue;
                    }
                }
#endif
                if (!slice_projection(*op,slice_mode)) continue;
                if (begin<i) {
                    auto prefix=ggml_graph_view(g,begin,i);
                    auto rc=original(backend,&prefix);
                    if (rc!=GGML_STATUS_SUCCESS) return rc;
                }
                int span=1;
#ifdef MICRO_SAMPLES
                span=op->op==GGML_OP_MUL_MAT_ID?std::min(4,slice_width):slice_width;
#endif
                for (int j=0;j<slice_width;j+=span) {
                    ggml_tensor row=*op,input=*op->src[1],*only=&row;
                    ggml_tensor ids;
                    if (op->op==GGML_OP_MUL_MAT_ID) {
                        ids=*op->src[2];
                        slice_expert(row,input,ids,j,slice_width,span);
                    } else if (span>1) sample_columns(row,input,span);
                    else slice_column(row,input,j,slice_width);
                    auto single=ggml_graph_view(g,i,i+1);
                    single.nodes=&only;
                    auto rc=original(backend,&single);
                    if (rc!=GGML_STATUS_SUCCESS) return rc;
                    sliced+=span;
                    submissions++;
                }
                begin=i+1;
            }
            if (begin) {
                auto suffix=ggml_graph_view(g,begin,g->n_nodes);
                auto rc=begin==g->n_nodes?GGML_STATUS_SUCCESS:original(backend,&suffix);
                if (rc==GGML_STATUS_SUCCESS && bridging()) queue_inputs(backend,g);
                return rc;
            }
        }
#endif
        auto status=original(backend,g);
#endif
        if (status==GGML_STATUS_SUCCESS && bridging()) queue_inputs(backend,g);
        return status;
    };
    if (!pending_down) return submit(graph);
    // Check the full multiply, eight views, seven adds and residual edge
    // before substituting a single vector per position for the eight.
    auto **v=ggml_graph_nodes(graph);
    int n=ggml_graph_n_nodes(graph),tokens=pending_down->ne[2];
    if (strcmp(ggml_backend_name(backend),"CUDA0") || n<17 || v[0]->op!=GGML_OP_MUL ||
            v[0]->src[0]!=pending_dst || v[16]->op!=GGML_OP_ADD || v[16]->src[0]!=v[15])
        throw std::runtime_error("Unexpected routed GPU continuation");
    auto *w=v[0]->src[1],*out=v[15];
    if (w->type!=GGML_TYPE_F32 || w->ne[0]!=1 || w->ne[1]!=8 || ggml_nelements(w)!=8*tokens ||
            !ggml_is_contiguous(w) || out->type!=GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            out->ne[0]!=2048 || ggml_nelements(out)!=2048*tokens)
        throw std::runtime_error("Unexpected routed weight layout");
    for (int j=0;j<8;j++) {
        auto *view=v[j+1];
        if (view->op!=GGML_OP_VIEW || view->src[0]!=v[0] || view->view_offs!=j*2048*sizeof(float) ||
                view->nb[1]!=8*2048*sizeof(float) || (j && (v[8+j]->op!=GGML_OP_ADD ||
                v[8+j]->src[1]!=view || v[8+j]->src[0]!=v[j==1?1:7+j])))
            throw std::runtime_error("Unexpected routed sum order");
    }
    alignas(64) static float weights[128*8],merged[128*2048],reference[128*2048];
    bool pinned=bridging();
    if (pinned && (incoming_norm || incoming_ids || incoming_weights!=w))
        throw std::runtime_error("Incomplete pinned input handoff");
    if (!pinned || audit) ggml_backend_tensor_get(w,weights,0,ggml_nbytes(w));
    if (pinned && audit) {
        if (memcmp(weights,staging->weights,ggml_nbytes(w))) throw std::runtime_error("Pinned weights mismatch");
        counts.bridge_checked+=8*tokens;
    }
    auto *result=pinned?staging->merged:merged;
    merge_experts(static_cast<const float *>(pending_down->data),pinned?staging->weights:weights,result,tokens);
    incoming_weights=nullptr;
    pending_down=pending_dst=nullptr;
    if (audit) {
        auto head=ggml_graph_view(graph,0,16);
        auto status=original(backend,&head);
        if (status!=GGML_STATUS_SUCCESS) return status;
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(out,reference,0,ggml_nbytes(out));
        if (memcmp(reference,result,ggml_nbytes(out))) throw std::runtime_error("CPU routed sum mismatch");
        counts.merge_checked+=2048*tokens;
    }
    if (pinned) {
        // No reuse until the next scheduler wait (or final greedy sync).
        ggml_backend_tensor_set_async(backend,out,result,0,ggml_nbytes(out));
        if (audit) {
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(out,reference,0,ggml_nbytes(out));
            if (memcmp(result,reference,ggml_nbytes(out))) throw std::runtime_error("Pinned return mismatch");
            counts.bridge_checked+=2048*tokens;
        }
        counts.bridged+=tokens;
    } else ggml_backend_tensor_set(out,result,0,ggml_nbytes(out));
    counts.merged+=tokens;
    auto rest=ggml_graph_view(graph,16,n);
    return submit(&rest);
}

int split_token() {
    // Join even on EOS: charge the final speculative upload and do not
    // allow a subsequent request to race with the previous one.
    if (updates.valid()) updates.get();
    if (selected<0) throw std::runtime_error("Missing CUDA greedy result");
    int token=selected;
    selected=-1;
    return token;
}

#ifdef MICRO_WIDTH
static int *choice_rows=nullptr;
static int score_width=0;
void split_score(int *choices,int width) {
    if (choice_rows) throw std::runtime_error("Missing score readback");
    choice_rows=choices;
    score_width=width;
}
#endif

// This split client consumes just one greedy ID per llama_decode, even
// for prefill. Only replace the final single-row readback in that mode.
// Audit keeps the full readback too, for the independent CPU sampler.
extern "C" void ggml_backend_tensor_get_async(ggml_backend_t backend,const ggml_tensor *t,
                                              void *dst,size_t offset,size_t size) {
    static auto original=reinterpret_cast<decltype(&ggml_backend_tensor_get_async)>(
        dlsym(RTLD_NEXT,"ggml_backend_tensor_get_async"));
    if (!original) std::abort();
    if (gpu && vocab_size && !strcmp(t->name,"result_output")) {
#ifdef MICRO_WIDTH
        if (choice_rows) {
            if (offset || size!=score_width*vocab_size*sizeof(float) || t->type!=GGML_TYPE_F32 ||
                t->ne[0]!=vocab_size || ggml_nrows(t)!=score_width || !ggml_is_contiguous(t) ||
                strcmp(ggml_backend_name(backend),"CUDA0"))
                throw std::runtime_error("Unexpected score layout");
            ggml_backend_synchronize(backend);
            auto logits=static_cast<const float *>(t->data);
            for (int i=0;i<score_width;i++) choice_rows[i]=split_argmax(gpu,logits+i*vocab_size,vocab_size);
            choice_rows=nullptr;
            return;
        }
#endif
        if (selected!=-1 || offset || size!=vocab_size*sizeof(float) ||
            t->type!=GGML_TYPE_F32 || t->ne[0]!=vocab_size || ggml_nrows(t)!=1 ||
            !ggml_is_contiguous(t) || strcmp(ggml_backend_name(backend),"CUDA0"))
            throw std::runtime_error("Unexpected CUDA logits layout");
        // The backend owns the producer stream. Finish its output projection
        // before accessing the row from Micro's nonblocking stream.
        ggml_backend_synchronize(backend);
        selected=split_argmax(gpu,static_cast<const float *>(t->data),vocab_size);
        if (!audit) return;
    }
    original(backend,t,dst,offset,size);
}

void split_step() {
    step_graphs=0;
    stamp=Timer::now();
}
void split_decoded() { counts.tail_ns+=tick(); }
void split_sampled() {
#ifdef MICRO_WIDTH
    if (updates.valid()) updates.get();
#endif
    counts.sample_ns+=tick();
}

void split_request(int threshold,bool preload,const std::string &down,int cpu,bool neurons,int reuse) {
    if (fixed_pairs<14 && reuse!=3) throw std::invalid_argument("Elastic slots require reuse mode 3");
#ifdef MICRO_JOINED
    if (threshold!=1 || reuse!=3) throw std::invalid_argument("Joined slots require dispatch 1 and reuse 3");
#else
    if ((fixed_pairs>14 || fixed_down>3) && reuse) throw std::invalid_argument("Mapped slots require fixed placement");
#endif
    if (reuse<0 || reuse>3 || (reuse && (!preload || down!="overlap" || neurons || !vocab_size)))
        throw std::invalid_argument("Reuse requires prompt prediction, overlap and GPU greedy without drafting");
    early=reuse&1;
    refresh=reuse&2;
    if (cpu<0 || cpu>9 || (cpu && !threshold) || (cpu>=7 && neurons))
        throw std::invalid_argument("Invalid CPU Q3 policy");
    cpu_q3=cpu;
    calibrate=neurons;
    draft_counts={};
    if (neurons) {
        if (!threshold || down=="off" || cpu<2 || drafting)
            throw std::invalid_argument("Neuron draft requires split decode, CPU Q3 and down execution");
        for (auto &layer:masks) for (auto &mask:layer) mask={};
    }
    if (threshold<0 || threshold>8 || (preload && (!threshold || !reserve)) || (threshold && decode))
        throw std::invalid_argument("Invalid adaptive dispatch settings");
    minimum=threshold;
    predict=preload;
    down_enabled=down!="off";
    overlap=down=="overlap";
    down_predict=down=="prompt" || down=="both" || overlap;
    if (down_enabled) {
        if (down_layers.size()!=26 || !predict || (!down_predict && down!="fixed" && down!="tiles"))
            throw std::invalid_argument("Invalid down policy");
        for (auto &bank:down_banks) {
            if (down=="both" || down=="fixed" || overlap) bank.active=bank.fixed;
            else bank.active.fill(-1);
        }
    }
    generating=false;
    if (predict) for (auto &f:forecasts) {
        f.slot.fill(-1);
        f.next_pair=fixed_pairs;
        f.next_down=fixed_down;
        f.issued=false;
        f.scores.fill(0);
    }
}

void split_finish_prompt() {
#ifdef MICRO_WAVE
    if (pending_wave.count) throw std::runtime_error("Unconsumed prompt wave");
#endif
    if (predict) split_wait(gpu);
    if (overlap) down_wait(gpu);
    generating=true;
}

void split_drafting(bool enabled) {
    if (!calibrate || !generating || enabled==drafting) std::abort();
    drafting=enabled;
    std::swap(counts,draft_counts);
}

SplitCounts split_draft_counts() { return draft_counts; }

void split_close() {
    if (updates.valid()) updates.get();
    split_destroy(gpu);
    gpu=nullptr;
    banks.clear();
    down_layers.clear();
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
    if (timing && generating) {
        (step_graphs++?counts.gaps_ns:counts.first_ns)+=tick();
        counts.graphs++;
    }
    auto *ctx=ggml_init({ggml_graph_overhead_custom(3*n,false)+1024,nullptr,true});
    auto *view=ggml_new_graph_custom(ctx,3*n,false);
    std::vector<ggml_tensor> ops;
    ops.reserve(3*n);
    for (int i=0;i<n;i++) {
        if (!matches(*nodes[i])) {
            ggml_graph_add_node(view,nodes[i]);
            continue;
        }
        auto add=[&](const ggml_tensor &op) -> ggml_tensor & {
            auto &t=ops.emplace_back(*nodes[i]);
            t.op=op.op;
            memcpy(t.op_params,op.op_params,sizeof(t.op_params));
            ggml_graph_add_node(view,&t);
            return t;
        };
        if (nodes[i]->ne[0]==2048) add(down_op);
        else if (generating && minimum && nodes[i]->ne[2]==1) {
            if (i+1>=n || !partners(nodes[i],nodes[i+1])) {
                fprintf(stderr,"Expected adjacent gate/up projections at %s\n",nodes[i]->name);
                std::abort();
            }
            add(paired).src[3]=nodes[i+1];
            if (audit && !drafting) add(checker);
            ++i;
        } else {
            if (early && !generating) add(prepare);
            add(custom);
        }
        if (audit && !drafting) add(checker);
    }
    auto status=original(view,plan);
    ggml_free(ctx);
    if (tail_ready) {
        tail_ready=false;
        updates=std::async(std::launch::async,refresh_slots);
    }
    if (timing && generating) counts.graphs_ns+=tick();
    return status;
}
