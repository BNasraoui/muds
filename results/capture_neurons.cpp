// Dump the signed bytes entering each FFN down projection, in neuron order.
// The same prompts and forced IDs can be replayed across model sizes.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <fstream>
#include <random>

using Json = nlohmann::json;
static CUdeviceptr samples;
static int recorded;

extern "C" void __real_micro_project(uint64_t, uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle, uint32_t slot) {
    if (samples && slot%4 == 3) {
        auto &g = *reinterpret_cast<Micro *>(handle);
        if (g.count != 1 || int(slot/4) != recorded++) std::abort();
        const int ff = g.shape.ff;
        if (g.status == CUDA_SUCCESS)
            g.status = cuMemcpyDtoDAsync(samples+(slot/4)*ff, g.quant+ff/8, ff, g.stream);
    }
    __real_micro_project(handle, slot);
}

int main(int argc, char **argv) try {
    if (argc < 5) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    if (!model) throw std::runtime_error("Cannot load vocabulary");
    Micro g(argv[1]);
    const int layers = g.shape.layers, ff = g.shape.ff, blocks = ff/32;
    auto device = g.alloc(layers*ff);
    std::vector<uint32_t> raw(layers*ff/4), ordered(raw.size());
    std::ofstream output(argv[2], std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    Json bits = Json::array(), cases = Json::array();
    for (int l=0; l<layers; ++l) bits.push_back(g.weights[4*l+3].bits);
    auto record = [&](int token) {
        if (token<0 || token>=vocab_size || g.length >= context_len)
            throw std::runtime_error("Invalid input");
        int state[] = {g.length, token};
        cuda_check(cuMemcpyHtoD(g.state, state, sizeof(state)));
        recorded = g.first = 0;
        g.count = 1;
        samples = device;
        auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g), 1, g.shape.layers);
        samples = 0;
        cuda_check(g.status);
        if (!ok || recorded != layers) throw std::runtime_error("Incomplete trace");
        int next = g.read_token();
        ++g.length;
        cuda_check(cuMemcpyDtoH(raw.data(), device, layers*ff));
        for (int l=0; l<layers; ++l)
            for (int j=0; j<8; ++j)
                for (int b=0; b<blocks; ++b)
                    ordered[(l*blocks+b)*8+j] = raw[(l*8+j)*blocks+b];
        output.write(reinterpret_cast<const char *>(ordered.data()), layers*ff);
        return next;
    };
    if (std::string(argv[3]) == "--challenge") {
        std::ifstream file(argv[4]);
        auto tests = Json::parse(file);
        auto *vocab = llama_model_get_vocab(model.get());
        for (const auto &[category, prompts] : tests.items()) {
            for (std::string prompt : prompts) {
                auto input = tokenize(vocab, "<|im_start|>user\n"+prompt+
                                      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", 48);
                g.rewind(0);
                int next = -1;
                for (int id : input) next = record(id);
                Tokens answer;
                while (answer.size()<48 && !llama_vocab_is_eog(vocab, next)) {
                    answer.push_back(next);
                    next = record(next);
                }
                cases.push_back({{"category",category},{"prompt",prompt},{"input",input.size()},
                                 {"ids",answer},{"steps",input.size()+answer.size()}});
            }
            std::cerr << category << " complete\n";
        }
        std::mt19937 rng(1070);
        g.rewind(0);
        for (int i=0; i<512; ++i) record(std::uniform_int_distribution<int>(0,151642)(rng));
        cases.push_back({{"category","random"},{"input",512},{"steps",512}});
    } else
    for (int i=3; i<argc; ++i) {
        std::ifstream file(argv[i]);
        auto tests = Json::parse(file);
        for (const auto &test : tests) {
            std::string prompt = test.at("prompt");
            Tokens ids = test.at("runs")[0].at("ids");
            if (ids.size()<2) throw std::runtime_error("Need two or more output IDs");
            auto input = tokenize(llama_model_get_vocab(model.get()), "<|im_start|>user\n"+prompt+
                                  "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", ids.size());
            g.rewind(0);
            int matches = g.predict(input) == ids.front();
            for (size_t t=0; t+1<ids.size(); ++t) matches += record(ids[t]) == ids[t+1];
            cases.push_back({{"prompt",prompt},{"steps",ids.size()-1},{"matches",matches},
                             {"split",i == 3 ? "fit" : "test"}});
        }
    }
    output.close();
    std::cout << Json{{"model",argv[1]},{"channels",ff},{"bits",bits},{"cases",cases}} << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
