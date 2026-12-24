// Hybrid Qwen3 MoE feasibility client. Each request starts with fresh KV.
#include <llama.h>
#include <ggml-cpu.h>
#include <nlohmann/json.hpp>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#ifdef MICRO_WIDTH_KV
#include "moe_width_kv.h"
#include <map>
#endif
#ifdef MICRO_SPLIT
#include "moe_gate.h"
#ifdef MICRO_GRAPH
#include "moe_graph.h"
#endif
#include "moe_split.h"
#include "moe_neuron.h"
#include <omp.h>
#include <sched.h>
#include <sstream>
#endif

using Json=nlohmann::json;
using Clock=std::chrono::steady_clock;
using Tokens=std::vector<llama_token>;

// Separate diagnostic mode. Reading routing IDs synchronizes every layer,
// so never use its times as a throughput result.
using Routes=std::array<std::vector<std::array<int32_t,8>>,48>;
static bool record_routes(ggml_tensor *tensor,bool ask,void *data) {
    int layer=-1;
    if (std::sscanf(tensor->name,"ffn_moe_topk-%d",&layer)!=1 || layer<0 || layer>=48) return false;
    if (ask) return true;
    if (tensor->type!=GGML_TYPE_I32 || tensor->ne[0]!=8 || tensor->nb[0]!=4) return false;
    auto &rows=(*static_cast<Routes *>(data))[layer];
    for (int i=0;i<tensor->ne[1];i++) {
        auto &row=rows.emplace_back();
        ggml_backend_tensor_get(tensor,row.data(),i*tensor->nb[1],sizeof(row));
    }
    return true;
}

static int number(const std::string &value,int limit) {
    size_t n;
    int x=std::stoi(value,&n);
    if (n!=value.size() || x<1 || x>limit) throw std::invalid_argument("Number out of range: "+value);
    return x;
}

#ifdef MICRO_SPLIT
// Use the same libgomp team as the CPU backend. Restore the original
// allowed mask when changing from pinned to unpinned in a tuning run.
static void workers(const cpu_set_t &allowed,int count,const std::string &cores) {
    std::istringstream list(cores);
    std::vector<int> ids;
    std::string entry;
    while (std::getline(list,entry,',')) {
        size_t n;
        int id=std::stoi(entry,&n);
        if (n!=entry.size() || id<0 || id>=CPU_SETSIZE || !CPU_ISSET(id,&allowed))
            throw std::invalid_argument("CPU outside process affinity");
        ids.push_back(id);
    }
    if (!cores.empty() && int(ids.size())!=count) throw std::invalid_argument("Wrong core count");
    int errors=0;
    #pragma omp parallel num_threads(count) reduction(+:errors)
    {
        cpu_set_t mask=allowed;
        if (!ids.empty()) {
            CPU_ZERO(&mask);
            CPU_SET(ids[omp_get_thread_num()],&mask);
        }
        if (omp_get_num_threads()!=count || sched_setaffinity(0,sizeof(mask),&mask)!=0) ++errors;
    }
    if (errors) throw std::runtime_error("Cannot apply CPU worker affinity");
}
#endif

int main(int argc,char **argv) try {
    if (argc<5 || argc>6) throw std::invalid_argument("Expected MODEL PLACEMENT COUNT json|warm|ask|trace [CAP]");
    std::string placement=argv[2],mode=argv[4];
    int count=number(argv[3],48);
    int limit=argc==6?number(argv[5],2047):256;
    bool trace=mode=="trace";
    bool json=mode=="json" || trace;
    if (!json && mode!="warm" && mode!="ask") throw std::invalid_argument("Unknown mode");
    if (!json) llama_log_set([](ggml_log_level level,const char *text,void *) {
        if (level==GGML_LOG_LEVEL_ERROR) std::cerr<<text;
    },nullptr);
    // Use pageable host RAM instead of pinning half the machine. Read all
    // host weights during load so a cold first request needn't page them in.
    bool local=placement=="local" || placement=="split";
    bool resident=placement=="resident" || placement=="local";
#ifdef MICRO_SPLIT
    if (placement!="split" || count!=26 || trace)
        throw std::invalid_argument("Split server expects split 26 without tracing");
    resident=true;
    bool audit=std::getenv("MOE_AUDIT")!=nullptr;
    bool gpu_greedy=std::getenv("MOE_GREEDY") && std::string(std::getenv("MOE_GREEDY"))=="1";
    bool greedy=false;
    int reductions=0,checked=0;
    const char *option=std::getenv("MOE_SPLIT_DECODE");
    bool split_decode=option && std::string(option)=="1";
    const char *policy=std::getenv("MOE_DISPATCH");
    int dispatch=policy?number(policy,8):0;
    const char *q3=std::getenv("MOE_CPU_Q3");
    int cpu=q3?number(q3,9):0;
    auto setting=[](const char *key,int fallback,int maximum) {
        const char *s=std::getenv(key);
        return s?number(s,maximum):fallback;
    };
    int threads=setting("MOE_THREADS",4,8),tile=setting("MOE_TILE",16,32);
    int balance=setting("MOE_BALANCE",0,2);
    int gate_mode=setting("MOE_GATE",0,2);
    int tail_mode=setting("MOE_TAIL",0,2);
    int reuse_mode=setting("MOE_REUSE",0,3);
    int dense_mode=setting("MOE_DENSE",0,3);
    int q4_mode=setting("MOE_CPU_Q4",0,5);
    int merge_mode=setting("MOE_MERGE",0,2);
    int bridge_mode=setting("MOE_BRIDGE",0,2);
    int elastic=setting("MOE_ELASTIC",0,3);
    int cta_mode=setting("MOE_CTA",0,6);
    std::string cores=std::getenv("MOE_CORES")?std::getenv("MOE_CORES"):"";
    cpu_set_t allowed;
    if (sched_getaffinity(0,sizeof(allowed),&allowed)) throw std::runtime_error("Cannot read CPU affinity");
    std::string last_cores;
    int last_threads=4;
    omp_set_dynamic(0);
    const char *neurons=std::getenv("MOE_NEURON");
    int depth=neurons?number(neurons,2):0;
    if (cpu && !dispatch) throw std::invalid_argument("MOE_CPU_Q3 requires MOE_DISPATCH");
    const char *preload=std::getenv("MOE_PREFETCH");
    bool reserve=preload && std::string(preload)=="1";
    const char *mode_down=std::getenv("MOE_DOWN");
    std::string down=mode_down?mode_down:"off";
    if (down!="off" && (!reserve || (down!="tiles" && down!="fixed" && down!="prompt" &&
                                      down!="both" && down!="overlap")))
        throw std::invalid_argument("MOE_DOWN requires MOE_PREFETCH=1 and tiles, fixed, prompt, both or overlap");
    if ((dispatch && split_decode) || (reserve && !dispatch))
        throw std::invalid_argument("Set MOE_DISPATCH=1..8 without MOE_SPLIT_DECODE to use adaptive mode");
#endif
    if (resident && setenv("GGML_CUDA_NO_PINNED","1",1)!=0)
        throw std::runtime_error("Could not select pageable memory");
    llama_backend_init();
    auto gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) throw std::runtime_error("No GPU backend loaded");
    size_t before,total,free;
    ggml_backend_dev_memory(gpu,&before,&total);
    auto cfg=llama_model_default_params();
    cfg.use_mmap=!resident;
#ifdef MICRO_CHILD
    if (placement!="child" || count!=48 || !json)
        throw std::invalid_argument("Expected child 48 json");
    cfg.n_gpu_layers=99;
#else
    std::string pattern;
    llama_model_tensor_buft_override overrides[2]{};
    if (placement=="layers") {
        cfg.n_gpu_layers=count;
    } else if (placement=="experts" || resident) {
        cfg.n_gpu_layers=99;
        // Keep only the expert banks from the first COUNT blocks on CPU.
        // Attention, routers and the final vocabulary projection stay on GPU.
        pattern="^blk\\.(";
        for (int i=0;i<count;i++) pattern+=(i?"|":"")+std::to_string(i);
        pattern+=")\\.ffn_(up|down|gate)_exps\\.";
        overrides[0]={pattern.c_str(),ggml_backend_cpu_buffer_type()};
        cfg.tensor_buft_overrides=overrides;
    } else throw std::invalid_argument("Choose layers, experts, resident or local");
#endif
#ifdef MICRO_MAP
    const char *map_plan=std::getenv("MOE_MAP");
#ifdef MICRO_PAGES
    if (!map_plan && std::getenv("MOE_EXTRA_DOWN")) throw std::invalid_argument("Extra downs require a map");
#endif
#ifndef MICRO_PAGES
    if (map_plan && setenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY","1",1)) throw std::runtime_error("Map unavailable");
#endif
#endif
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],cfg),llama_model_free);
#ifdef MICRO_MAP
    if (map_plan) unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
#endif
    if (!model) throw std::runtime_error("Cannot load MoE model; check available memory");
#ifdef MICRO_CHILD
    if (llama_model_n_params(model.get())!=16036608000ULL)
        throw std::invalid_argument("Expected a half-width calibration child");
#endif
    auto meta=[&](const char *key) {
        char value[128];
        int n=llama_model_meta_val_str(model.get(),key,value,sizeof(value));
        if (n<0 || n>=int(sizeof(value))) throw std::runtime_error(key);
        return std::string(value,n);
    };
    if (meta("general.architecture")!="qwen3moe" || llama_model_n_layer(model.get())!=48 ||
        meta("qwen3moe.expert_count")!="128" || meta("qwen3moe.expert_used_count")!="8")
        throw std::runtime_error("Expected Qwen3-30B-A3B");
    auto *vocab=llama_model_get_vocab(model.get());
    Routes routes;
    auto p=llama_context_default_params();
    if (trace) {
        p.cb_eval=record_routes;
        p.cb_eval_user_data=&routes;
    }
    p.n_ctx=2048;
    p.n_batch=2048;
    p.n_ubatch=128;
    p.n_threads=p.n_threads_batch=4;
    // Otherwise CUDA automatically uploads selected host weights for
    // batches of 32 or more, even with explicit CPU tensor placement.
    if (local) p.op_offload=false;
    p.type_k=p.type_v=GGML_TYPE_F16;
    p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),p),llama_free);
    if (!ctx) throw std::runtime_error("Failed to allocate context");
#ifdef MICRO_SPLIT
    split_init(model.get(),audit,split_decode,reserve,down!="off",elastic);
#endif
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(),llama_sampler_free);
    ggml_backend_dev_memory(gpu,&free,&total);
    if (json) {
        std::cout<<Json{{"target",argv[1]},{"engine","llama.cpp"},{"device",ggml_backend_dev_description(gpu)},
                        {"op_offload",p.op_offload},
#ifdef MICRO_SPLIT
                         {"split_slots",split_fixed_pairs()},{"elastic",elastic},
#ifdef MICRO_SMALL_RESULT
                         {"result_mib",3},
#endif
#ifdef MICRO_PLANES
                         {"planes",5},
#endif
#ifdef MICRO_MAP
                        {"map",map_plan?map_plan:""},
#ifdef MICRO_PAGES
                        {"extra_down",split_fixed_down()-3},
#ifdef MICRO_JOINED
                        {"joined_slots",split_capacity()},
#ifdef MICRO_WAVE
                        {"wave_limit",9},
#endif
#endif
#endif
#endif
                        {"audit",audit},{"split_decode",split_decode},
                        {"dispatch",dispatch},{"prefetch",reserve},{"down",down},{"cpu_q3",cpu},
                        {"neuron_depth",depth},
#endif
                        {"placement",placement},{"count",count},{"parameters",llama_model_n_params(model.get())},{"trace",trace},
                        {"context",p.n_ctx},{"threads",p.n_threads},{"experts",128},{"active",8},
                        {"gpu_total",total},{"gpu_free_before",before},{"gpu_free_ready",free}}<<std::endl;
    }
    auto ns=[](auto dt){return std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();};
    auto sample=[&]() {
#ifdef MICRO_SPLIT
        if (greedy) {
            llama_synchronize(ctx.get());
            int id=split_token();
            reductions++;
            if (audit) {
                if (llama_sampler_sample(sampler.get(),ctx.get(),-1)!=id)
                    throw std::runtime_error("GPU greedy mismatch");
                checked++;
            }
            return id;
        }
#endif
        return llama_sampler_sample(sampler.get(),ctx.get(),-1);
    };
    auto predict=[&](llama_token *tokens,int n) {
        if (llama_decode(ctx.get(),llama_batch_get_one(tokens,n))!=0) throw std::runtime_error("Decode failed");
        return sample();
    };
    std::string line;
    while (true) {
        if (mode=="warm") std::cerr<<"You> ";
        if (mode=="ask") {
            line.assign(std::istreambuf_iterator<char>(std::cin),{});
            if (line.empty()) throw std::invalid_argument("Empty prompt");
        } else if (!std::getline(std::cin,line)) break;
        auto start=Clock::now();
        Json req=json?Json::parse(line):Json{{"prompt",line},{"cap",limit}};
        // Instruct-2507 is non-thinking. Its chat template ends at assistant.
        auto prompt="<|im_start|>user\n"+req.at("prompt").get<std::string>()+
                    "<|im_end|>\n<|im_start|>assistant\n";
        int cap=req.at("cap");
        Tokens input(p.n_ctx);
        int n=llama_tokenize(vocab,prompt.data(),prompt.size(),input.data(),input.size(),true,true);
        if (n<=0 || cap<1 || cap>int(p.n_ctx)-n) {
            if (mode!="warm") throw std::invalid_argument("Prompt and cap must fit 2048 tokens");
            std::cerr<<"Prompt and cap must fit 2048 tokens\n";
            continue;
        }
        llama_memory_clear(llama_get_memory(ctx.get()),false);
        llama_sampler_reset(sampler.get());
#ifdef MICRO_SPLIT
        int minimum=dispatch?req.value("minimum",dispatch):0;
        bool predict_weights=reserve && req.value("prefetch",true);
        auto down_mode=down=="off"?down:req.value("down",down);
        int cpu_mode=cpu?req.value("cpu_q3",cpu):0;
        int draft_depth=depth?req.value("neuron_depth",depth):0;
        // The multi-position target changed an answer. Only the JSON
        // benchmark can request that diagnostic explicitly.
        bool serial=!req.value("experimental_batch",false);
        if (draft_depth<0 || draft_depth>depth) throw std::invalid_argument("Invalid draft depth");
        int team=req.value("threads",threads),rows=req.value("tile",tile),discount=req.value("balance",balance);
        std::string pin=req.value("cores",cores);
        bool timeline=req.value("timeline",false);
        greedy=req.value("gpu_greedy",gpu_greedy);
        int gate=req.value("gate",gate_mode);
        int tail_kernel=req.value("tail",tail_mode);
        int dense=req.value("dense",dense_mode);
        int cta=req.value("cta",cta_mode);
        if (cta<0 || cta>6 || (cta && !dense) || (cta>=2 && gate!=2) || (cta>=3 && dense!=1) ||
                (cta>=5 && tail_kernel!=2))
            throw std::invalid_argument("Staged inputs require dense and optionally one-warp gate");
        if (gate<0 || gate>2 || tail_kernel<0 || tail_kernel>2 || dense<0 || dense>3 ||
                ((gate || tail_kernel || dense) && draft_depth))
            throw std::invalid_argument("Expected GPU expert modes 0..2, dense 0..3 without drafting");
        reductions=checked=0;
        if (team<1 || team>8 || (draft_depth && (team!=4 || timeline || greedy)))
            throw std::invalid_argument("Invalid worker count or draft profiler");
        split_greedy(greedy?llama_vocab_n_tokens(vocab):0);
        if (team!=last_threads || pin!=last_cores) {
            workers(allowed,team,pin);
            llama_set_n_threads(ctx.get(),team,team);
            last_threads=team;
            last_cores=pin;
        }
        int q4=req.value("cpu_q4",q4_mode);
        if (q4 && (down_mode=="off" || draft_depth)) throw std::invalid_argument("Q4 requires full down execution");
        split_execution(rows,discount,timeline,q4);
        int reuse=req.value("reuse",reuse_mode);
        split_request(minimum,predict_weights,down_mode,cpu_mode,draft_depth!=0,reuse);
        int merge=req.value("merge",merge_mode);
        if (merge && (down_mode=="off" || draft_depth)) throw std::invalid_argument("Merge requires full down execution");
        int bridge=req.value("bridge",bridge_mode);
        split_merge(merge,bridge);
#ifdef MICRO_WIDTH
        // Diagnostic binary only: score a suffix of a real input prompt
        // at several batch widths. None of these positions are answers.
        int width=req.at("width");
        int prefix=n-64;
        if (!json || prefix<8 || width<1 || width>64 || 64%width || !greedy || reuse || draft_depth || audit)
            throw std::invalid_argument("Expected a scoring request");
        predict(input.data(),prefix);
        split_finish_prompt();
        split_counts();
        split_execution(rows,discount,true,q4);
        std::array<int8_t,64> logits;
        logits.fill(1);
        std::array<int,64> choices;
        choices.fill(-1);
        if (width==1) gate_begin(gate,tail_kernel,dense,false,cta);
#ifdef MICRO_SLICE
        int serial_projection=req.at("slice");
        if (serial_projection<0 || serial_projection>3 || (width==1 && serial_projection))
            throw std::invalid_argument("Invalid projection diagnostic");
        split_slice(serial_projection,width);
#ifdef MICRO_MULTI
        multi_begin(width);
#endif
#endif
        auto score_start=Clock::now();
        for (int i=0;i<64;i+=width) {
            auto batch=llama_batch_get_one(input.data()+prefix+i,width);
            batch.logits=logits.data();
            split_score(choices.data()+i,width);
            split_step();
            if (llama_decode(ctx.get(),batch)) throw std::runtime_error("Score failed");
            llama_synchronize(ctx.get());
            split_decoded();
            split_sampled();
        }
        auto score_time=ns(Clock::now()-score_start);
        if (width==1) gate_end(64);
        auto cost=split_counts();
        Json score={{"task",req.at("task")},{"width",width},{"input",n},{"prefix",prefix},
                        {"choices",choices},{"graphs",cost.graphs},{"wall_ns",score_time},
                        {"host_ns",cost.graphs_ns},{"tail_ns",cost.tail_ns},
                        {"rest_ns",cost.gaps_ns+cost.first_ns+cost.sample_ns}};
#ifdef MICRO_SLICE
#ifdef MICRO_SAMPLES
        score["submissions"]=split_submissions();
#ifdef MICRO_MULTI
        score["multi"]=multi_begin(0);
#endif
#endif
        int sliced=split_slice(0,0);
        constexpr int expected_projections[]={0,3*48,5*48,5*48+3*22+1};
        if (sliced!=expected_projections[serial_projection]*64)
            throw std::runtime_error("Incomplete projection diagnostic");
        score["slice"]=serial_projection;
        score["sliced"]=sliced;
#endif
#ifdef MICRO_WIDTH_KV
        static std::map<std::string,std::vector<uint8_t>> references;
        std::vector<uint8_t> snapshot(llama_state_seq_get_size(ctx.get(),0));
        if (snapshot.empty() || llama_state_seq_get_data(ctx.get(),snapshot.data(),snapshot.size(),0)!=snapshot.size())
            throw std::runtime_error("Could not read sequence snapshot");
        if (width==1) references.try_emplace(prompt,snapshot);
        score["kv_changed"]=compare_kv(references.at(prompt),snapshot,n);
        score["cta"]=cta;
        score["cpu_q4"]=q4;
        score["merge"]=merge;
        score["bridge"]=bridge;
#endif
        std::cout<<score<<std::endl;
        continue;
#endif
        int proposed=0,rounds=0,accepted=0,verified=0;
        int64_t draft_ns=0,verify_ns=0;
#endif
        if (trace) for (auto &layer:routes) layer.clear();
#ifdef MICRO_PAGES
        pages_prompt(n);
#endif
        auto prefill=Clock::now();
        Tokens ids{predict(input.data(),n)};
#ifdef MICRO_SPLIT
        split_finish_prompt();
#ifdef MICRO_PAGES
        pages_check(0);
#endif
        auto prompt_counts=split_counts();
        gate_begin(gate,tail_kernel,dense,audit,cta);
#ifdef MICRO_GRAPH
        int graph=req.at("graph"),compare=req.value("compare",0);
        if (draft_depth || audit || !json || !greedy) throw std::invalid_argument("Expected graph diagnostic");
        graph_begin(graph,compare);
#endif
#endif
        auto ready=Clock::now();
        std::string text;
        auto emit=[&](int id) {
            if (llama_vocab_is_eog(vocab,id)) return;
            char buf[2048];
            int len=llama_token_to_piece(vocab,id,buf,sizeof(buf),0,true);
            if (len<0) throw std::runtime_error("Bad token piece");
            if (json) text.append(buf,len);
            else std::cout.write(buf,len).flush();
        };
        if (!json) emit(ids.back());
        while (int(ids.size())<cap && !llama_vocab_is_eog(vocab,ids.back())) {
#ifdef MICRO_SPLIT
            if (draft_depth && int(ids.size())+1<cap) {
                int before_round=ids.size(),pos=n+before_round-1;
                auto memory=llama_get_memory(ctx.get());
                auto rewind=[&](int end) {
                    if (llama_memory_seq_pos_max(memory,0)==end-1) return;
                    if (!llama_memory_seq_rm(memory,0,end,-1) || llama_memory_seq_pos_max(memory,0)!=end-1)
                        throw std::runtime_error("Speculative KV rollback failed");
                };
                auto draft=[&](int id){return predict(&id,1);};
                auto tick=Clock::now();
                split_drafting(true);
                auto verify=[&](int *tokens,int size) {
                    split_drafting(false);
                    draft_ns+=ns(Clock::now()-tick);
                    tick=Clock::now();
                    if (serial) return verify_serial(tokens,size,[&](int id){return predict(&id,1);},
                        [&](int id){return llama_vocab_is_eog(vocab,id);},verified);
                    auto batch=llama_batch_get_one(tokens,size);
                    int8_t outputs[]={1,1,1};
                    batch.logits=outputs;
                    if (llama_decode(ctx.get(),batch)!=0) throw std::runtime_error("Verification failed");
                    std::array<int,3> target{};
                    for (int i=0;i<size;i++) target[i]=llama_sampler_sample(sampler.get(),ctx.get(),i);
                    verified+=size;
                    return target;
                };
                auto append=[&](int id) {
                    ids.push_back(id);
                    if (!json) emit(id);
                };
                proposed+=speculate(ids.back(),pos,cap-before_round,draft_depth,draft,rewind,verify,
                                    [&](int id){return llama_vocab_is_eog(vocab,id);},append);
                verify_ns+=ns(Clock::now()-tick);
                rounds++;
                accepted+=int(ids.size())-before_round-1;
                if (llama_memory_seq_pos_max(memory,0)!=n+int(ids.size())-2)
                    throw std::runtime_error("Speculative KV position mismatch");
                continue;
            }
            if (timeline) {
                split_step();
                if (llama_decode(ctx.get(),llama_batch_get_one(&ids.back(),1))!=0)
                    throw std::runtime_error("Profile decode failed");
                split_decoded();
                ids.push_back(sample());
                split_sampled();
            } else
#endif
            {
                ids.push_back(predict(&ids.back(),1));
            }
            if (!json) emit(ids.back());
        }
        auto render=Clock::now();
        bool eog=llama_vocab_is_eog(vocab,ids.back());
#ifdef MICRO_SPLIT
        auto stats=split_counts();
#ifdef MICRO_GRAPH
        auto replay=graph_end(int(ids.size())-1);
#endif
        auto tail=gate_end(int(ids.size())-1);
#ifdef MICRO_PAGES
        pages_check(int(ids.size())-1);
#endif
        if (stats.merged!=(merge?26*(int(ids.size())-1):0) || prompt_counts.merged!=(merge==2?26*n:0))
            throw std::runtime_error("Incomplete CPU merge coverage");
        if (stats.bridged!=(bridge?26*(int(ids.size())-1):0) || prompt_counts.bridged!=(bridge==2?26*n:0))
            throw std::runtime_error("Incomplete pinned handoff coverage");
#endif
        if (json) {
            for (int id:ids) emit(id);
            Json row={{"task",req.at("task")},{"input",n},{"ids",ids},{"text",text},{"eog",eog},
                      {"reused",0},{"draft_reused",0},{"tokenize_ns",ns(prefill-start)},
                      {"prefill_ns",ns(ready-prefill)},{"decode_ns",ns(render-ready)},
                      {"render_ns",ns(Clock::now()-render)}};
            if (trace) row["routes"]=routes;
#ifdef MICRO_SPLIT
            row["decode_hot"]=stats.hot;
            row["decode_total"]=stats.total;
            row["minimum"]=minimum;
            row["gpu_greedy"]=greedy;
#ifdef MICRO_GRAPH
            row["graph"]=graph;
            row["segments"]={replay.eager,replay.captured,replay.replayed};
            row["compared"]=replay.compared;
#endif
            row["reductions"]=reductions;
            row["greedy_checked"]=checked;
            row["gate"]=gate;
            row["gate_launches"]=tail.launches;
            row["gate_checked"]=tail.checked;
            row["tail"]=tail_kernel;
            row["tail_launches"]=tail.tail_launches;
            row["tail_checked"]=tail.tail_checked;
            row["dense"]=dense;
            row["dense_launches"]=tail.dense_launches;
            row["dense_checked"]=tail.dense_checked;
            row["cta"]=cta;
            row["cta_launches"]=tail.cta_launches;
            row["qkv_reused"]=tail.qkv_reused;
            row["qkv_checked"]=tail.qkv_checked;
            row["merge"]=merge;
            row["merged"]=stats.merged+prompt_counts.merged;
            row["merge_checked"]=stats.merge_checked+prompt_counts.merge_checked;
            row["bridge"]=bridge;
            row["bridged"]=stats.bridged+prompt_counts.bridged;
            row["bridge_checked"]=stats.bridge_checked+prompt_counts.bridge_checked;
            row["reuse"]=reuse;
            row["early_hits"]=prompt_counts.early_hits;
            row["pair_changes"]=stats.pair_changes;
            row["down_changes"]=stats.down_changes;
            row["workers"]=stats.workers;
            row["prompt_workers"]=prompt_counts.workers;
            row["threads"]=team;
            row["cores"]=pin;
            row["tile"]=rows;
            row["balance"]=discount;
            if (timeline) {
                row["timeline"]={{"graphs",stats.graphs},{"start",stats.first_ns},{"gaps",stats.gaps_ns},
                                 {"expert",stats.graphs_ns},{"tail",stats.tail_ns},{"sample",stats.sample_ns}};
            }
            row["prefetch"]=predict_weights;
            row["launches"]=stats.launches;
            row["groups"]=stats.groups;
            row["uploads"]=prompt_counts.uploads;
            row["predicted"]=stats.predicted;
            if (depth) {
                auto guesses=split_draft_counts();
                row["neuron_depth"]=draft_depth;
                row["serial_verifier"]=serial;
                row["draft"]={{"rounds",rounds},{"proposed",proposed},{"accepted",accepted},
                              {"verified",verified},{"draft_ns",draft_ns},{"verify_ns",verify_ns},
                              {"pruned_rows",guesses.pruned_rows},{"total",guesses.total},
                              {"hot",guesses.hot},{"down",guesses.down_total}};
            }
            if (cpu) {
                row["cpu_q3"]=cpu_mode;
                row["cpu_q4"]=q4;
                row["q4_prompt"]=prompt_counts.q4;
                row["q4_triples"]=prompt_counts.q4_triples;
                row["q4_decode"]=stats.q4[0];
                row["paired"]=prompt_counts.paired;
                row["quads"]=prompt_counts.quads;
                row["triples"]=prompt_counts.triples;
                row["offset_jobs"]=prompt_counts.offset_jobs;
                row["bias_prompt"]=prompt_counts.bias_jobs;
                row["bias_decode"]=stats.bias_jobs;
                row["singles"]=stats.singles;
                for (int i=0;i<4;i++) row["zero_tiles"].push_back(prompt_counts.zero_tiles[i]+stats.zero_tiles[i]);
            }
            if (down!="off") {
                row["down"]=down_mode;
                row["down_uploads"]=prompt_counts.down_uploads;
                auto report=[](const SplitCounts &c) {
                    return Json{{"total",c.down_total},{"hot",c.down_hot},{"predicted",c.down_predicted},
                                {"launches",c.down_launches},{"checked",c.down_checked}};
                };
                row["down_prompt"]=report(prompt_counts);
                row["down_decode"]=report(stats);
            }
            row["split_hot"]=prompt_counts.hot+stats.hot;
            row["split_total"]=prompt_counts.total+stats.total;
            row["split_checked"]=prompt_counts.checked+stats.checked;
#endif
            std::cout<<row.dump(-1,' ',false,Json::error_handler_t::replace)<<std::endl;
        } else {
            std::cout<<std::endl;
            if (!eog) std::cerr<<"Reached output cap\n";
            if (mode=="ask") break;
        }
    }
    sampler.reset();
#ifdef MICRO_SPLIT
    split_close();
#endif
    ctx.reset();
    model.reset();
    llama_backend_free();
} catch (const std::exception &e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
