// Fresh histories and independent outputs. This driver uses the shipping
// Micro prefill, GPU graph and speculative verifier directly.
#define main micro_cli_main
#include "main.cpp"
#undef main

using Json = nlohmann::json;

static Json run(Micro &target,Micro &draft,const llama_vocab *vocab,const Tokens &input,int cap,bool spec) {
    Tokens history = input,ids;
    target.rewind(0);
    draft.rewind(0);
    auto start = Clock::now();
    int first = target.predict(input);
    if (spec) draft.predict(input);
    auto ready = Clock::now();
    auto stats = decode_greedy(target,spec ? &draft : nullptr,spec ? adaptive_width : 0,
                               vocab,history,first,cap,[&](int id){ids.push_back(id);});
    auto done = Clock::now();
    std::string text;
    for (int id : ids) if (!llama_vocab_is_eog(vocab,id)) text += piece(vocab,id);
    auto ms = [](auto dt){return std::chrono::duration<double,std::milli>(dt).count();};
    return {{"ids",ids},{"text",text},{"eog",llama_vocab_is_eog(vocab,ids.back())},
            {"passes",stats.passes},{"accepted",stats.accepted},{"rejected",stats.rejected},
            {"prefill_ms",ms(ready-start)},{"decode_ms",ms(done-ready)}};
}

int main(int argc,char **argv) try {
    if (argc!=3) return 2;
    llama_log_set([](ggml_log_level,const char *,void *) {},nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],cfg),llama_model_free);
    Micro target(argv[1]),draft(argv[2],true);
    if (!model || !target.shape.untied || draft.shape.hidden!=1024) return 2;
    auto *vocab = llama_model_get_vocab(model.get());
    char name[128];
    int clock,bus,driver;
    cuda_check(cuDeviceGetName(name,sizeof(name),0));
    cuda_check(cuDeviceGetAttribute(&clock,CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,0));
    cuda_check(cuDeviceGetAttribute(&bus,CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,0));
    cuda_check(cuDriverGetVersion(&driver));
    size_t blocks = 0,head = 0;
    auto bytes = [](const Matrix &m) -> size_t {
        if (!m.rows) return 0;
        size_t n = size_t(m.rows)*m.blocks;
        return n*(m.bits*4+(m.bits==6 ? 4 : 2))+(m.bits==4 ? n/2 : 0);
    };
    for (size_t i=0;i<target.weights.size();++i) {
        auto &total = i+1==target.weights.size() ? head : blocks;
        total += bytes(target.weights[i])+bytes(target.tail[i]);
    }
    std::cout << Json{{"device",name},{"memory_khz",clock},{"bus_bits",bus},{"cuda_driver",driver},
                      {"block_bytes",blocks},{"head_bytes",head},{"target",argv[1]},{"draft",argv[2]}} << std::endl;
    auto warm = tokenize(vocab,"A small warmup to upload both graphs.",12);
    for (bool spec : {false,true}) run(target,draft,vocab,warm,12,spec);
    std::string line;
    while (std::getline(std::cin,line)) {
        auto task = Json::parse(line);
        auto prompt = "<|im_start|>user\n"+task.at("prompt").get<std::string>()+
                      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto input = tokenize(vocab,prompt,1);
        int cap = std::min(task.at("cap").get<int>(),context_len-int(input.size()));
        bool reverse = task.at("reverse");
        Json result = {{"task",task.at("task")},{"input",input.size()},{"cap",cap},{"reverse",reverse}};
        for (bool spec : {reverse,!reverse})
            result[spec ? "auto" : "dense"] = run(target,draft,vocab,input,cap,spec);
        std::cout << result.dump(-1,' ',false,Json::error_handler_t::replace) << std::endl;
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
