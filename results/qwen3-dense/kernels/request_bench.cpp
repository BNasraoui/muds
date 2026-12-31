// The parent clocks the entire round trip. These internal timers are
// diagnostics only; the model never sees saved answers or benchmark tests.
#define main micro_cli_main
#include "main.cpp"
#undef main

using Json = nlohmann::json;
#ifdef MICRO_WIDE
#include "wide.hpp"
#endif
#ifdef MICRO_FLASH
#include "flash.hpp"
#ifdef MICRO_COLLECT
#include "collect_draft.hpp"
#endif
#endif

int main(int argc,char **argv) try {
    if (argc!=4) return 2;
    bool prefix = std::string(argv[3])=="prefix";
    if (!prefix && std::string(argv[3])!="fresh") return 2;
    llama_log_set([](ggml_log_level,const char *,void *) {},nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],cfg),llama_model_free);
#ifdef MICRO_WIDE
    wide.configure();
#endif
#ifdef MICRO_FLASH
    Micro target(argv[1]);
    wide.init_target(target);
#ifdef MICRO_COLLECT
    CollectDraft draft(target,argv[2]);
    using Experiment=Verified<CollectDraft>;
#else
    FlashDraft draft(target,argv[2]);
#endif
    if (!model || !target.shape.untied) return 2;
#else
    Micro target(argv[1]),draft(argv[2],true);
    if (!model || !target.shape.untied || draft.shape.hidden!=1024) return 2;
#ifdef MICRO_WIDE
    wide.init(target,draft);
#endif
#endif
    auto *vocab = llama_model_get_vocab(model.get());
    char device[128];
    int clock,bus;
    cuda_check(cuDeviceGetName(device,sizeof(device),0));
    cuda_check(cuDeviceGetAttribute(&clock,CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,0));
    cuda_check(cuDeviceGetAttribute(&bus,CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,0));
    std::cout << Json{{"mode",argv[3]},{"device",device},{"memory_khz",clock},
                      {"bus_bits",bus},{"target",argv[1]},{"draft",argv[2]}} << std::endl;
    auto ns = [](auto dt){return std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();};
    Tokens history;
    std::string line;
    while (std::getline(std::cin,line)) {
        auto start = Clock::now();
        auto request = Json::parse(line);
        auto prompt = "<|im_start|>user\n"+request.at("prompt").get<std::string>()+
                      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        int cap = request.at("cap");
        auto input = tokenize(vocab,prompt,cap);
#ifdef MICRO_FLASH
        draft.candidates(vocab,input);
#endif
        size_t p = 0;
        while (prefix && p<history.size() && p+1<input.size() && input[p]==history[p]) ++p;
        target.rewind(p);
        int q = std::min(int(p),draft.length);
        draft.rewind(q);
        history = input;
        auto prefill = Clock::now();
#ifdef MICRO_WIDE
        Experiment experiment{target,draft,vocab,history,{}, {},cap};
        bool more=experiment.begin(p,prompt);
        auto ready=Clock::now();
        if (more) experiment.generate();
        auto &ids=experiment.ids;
        auto stats=experiment.stats;
#else
        int first = target.predict(Input(input).subspan(p));
        draft.predict(Input(input).subspan(q));
        auto ready = Clock::now();
        Tokens ids;
        auto stats = decode_greedy(target,&draft,adaptive_width,vocab,history,first,cap,
                                   [&](int id){ids.push_back(id);});
#endif
        auto rendered = Clock::now();
        std::string text;
        for (int id : ids) if (!llama_vocab_is_eog(vocab,id)) text += piece(vocab,id);
        auto done = Clock::now();
        Json row = {{"task",request.at("task")},{"ids",ids},{"text",text},{"input",input.size()},
                    {"eog",llama_vocab_is_eog(vocab,ids.back())},{"reused",p},{"draft_reused",q},
                    {"passes",stats.passes},{"accepted",stats.accepted},{"rejected",stats.rejected},
                    {"tokenize_ns",ns(prefill-start)},{"prefill_ns",ns(ready-prefill)},
                    {"decode_ns",ns(rendered-ready)},{"render_ns",ns(done-rendered)}};
#ifdef MICRO_WIDE
        row["context_limit"]=context_len;
        row["opening"]=experiment.opening;
        row["draft_ns"]=experiment.draft_ns;
        row["proposals"]=experiment.proposals;
        row["width"]=wide.width;
        row["gap"]=wide.threshold;
        row["shortlist"]=wide.shortlist;
        row["copy"]=wide.copy;
        row["draft4"]=wide.compress;
        row["copied"]=experiment.copied;
        row["grouped"]=wide.grouped;
        row["tuned"]=wide.tuned;
        row["tail"]=wide.tail;
        row["simt"]=wide.simt;
        row["stage"]=wide.stage;
        row["panel"]=wide.aligned;
        if (wide.shared_tail) row["shared_tail"]=true;
        row["panels"]=wide.panels;
        row["vocab"]=wide.vocab;
        row["fuse"]=wide.fuse;
        row["paired_attention"]=wide.reuse_kv;
#ifdef MICRO_FLASH
        row["trim"]=draft.trim;
        row["draft_block"]=draft.block;
        row["draft_head"]=draft.tiny_head?4:6;
        row["carry"]=draft.carry;
        row["shuffle"]=draft.shuffle;
        row["context_panel"]=draft.context_panel;
        row["mapped_panel"]=draft.mapped_panel;
        row["adaptive_verify"]=draft.adaptive_verify;
        if (draft.extra_choices) row["fan"]=true;
        if (draft.soft_fan) {
            row["soft_fan"]=true;
            row["soft_rounds"]=draft.soft_rounds;
        }
        if (draft.half_module) row["draft8"]=true;
        if (draft.causal) row["causal_draft"]=true;
        if (wide.long_tile) row["long_tile"]=true;
        row["narrow_rounds"]=draft.narrow_rounds;
        row["solo_rounds"]=draft.solo_rounds;
        row["lexicon"]=draft.lexicon.size();
        if (wide.shortlist) {
            row["draft_rows"]=draft.draft_rows;
            row["draft_positions"]=draft.draft_positions;
        }
        row["tree"]=wide.tree;
        row["policy"]=draft.policy;
        row["reprice"]=draft.reprice;
        row["forks"]=experiment.forks;
        row["alternate"]=experiment.alternate;
        row["paths"]=wide.paths;
        row["branches"]=experiment.branches;
        row["secondary"]=experiment.secondary;
#endif
#endif
        std::cout << row.dump(-1,' ',false,Json::error_handler_t::replace) << std::endl;
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
