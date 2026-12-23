// Compare identical uncaptured schedules with and without pre-RoPE QKV
// memoization. Audit only: the production one-token graph stays unchanged.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <cstring>
#include <fstream>
#include <unordered_map>

using Json = nlohmann::json;
static CUdeviceptr cached;
static bool hit;
constexpr size_t row_bytes = 6144*sizeof(float);
extern "C" void __real_micro_project(uint64_t, uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle, uint32_t slot) {
    if (slot || !cached) return __real_micro_project(handle, slot);
    auto &g = *reinterpret_cast<Micro *>(handle);
    if (!hit) __real_micro_project(handle, slot);
    if (g.status == CUDA_SUCCESS)
        g.status = cuMemcpyDtoDAsync(hit ? g.scratch : cached, hit ? cached : g.scratch,
                                    row_bytes, g.stream);
}

int main(int argc, char **argv) try {
    if (argc < 3) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    Micro g(argv[1]);
    if (!model || g.shape.hidden != 4096) return 2;
    auto table = g.alloc(context_len*row_bytes);
    int steps = 0, hits = 0;
    double elapsed[2][2]{};
    Vector scores[2] = {Vector(vocab_size),Vector(vocab_size)};
    for (int i=2; i<argc; ++i) {
        std::ifstream file(argv[i]);
        auto cases = Json::parse(file);
        for (const auto &test : cases) {
            std::string prompt = test.at("prompt");
            Tokens ids = test.at("runs")[0].at("ids");
            auto input = tokenize(llama_model_get_vocab(model.get()), "<|im_start|>user\n"+prompt+
                                  "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", ids.size());
            g.rewind(0);
            if (g.predict(input) != ids.at(0)) throw std::runtime_error("Initial token mismatch");
            std::unordered_map<int,size_t> index;
            for (size_t t=0; t+1<ids.size(); ++t) {
                int state[] = {g.length, ids[t]};
                g.first = 0;
                g.count = 1;
                double ms[2];
                for (int order : {0,1}) {
                    int use = order ^ (steps%2);
                    auto start = Clock::now();
                    if (use) {
                        auto [entry, fresh] = index.emplace(ids[t],index.size());
                        hit = !fresh;
                        cached = table+entry->second*row_bytes;
                    }
                    cuda_check(cuMemcpyHtoD(g.state, state, sizeof(state)));
                    auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g), 1, g.shape.layers);
                    cuda_check(g.status);
                    if (!ok || g.read_token() != ids[t+1]) throw std::runtime_error("Token changed");
                    ms[use] = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                    cached = 0;
                    cuda_check(cuMemcpyDtoH(scores[use].data(), g.scores, vocab_size*4));
                }
                if (std::memcmp(scores[0].data(),scores[1].data(),vocab_size*4))
                    throw std::runtime_error("Logit bits changed");
                for (int use : {0,1}) elapsed[use][hit] += ms[use];
                ++g.length;
                ++steps;
                hits += hit;
            }
        }
    }
    std::cout << Json{{"steps",steps},{"hits",hits},{"verified_logits",size_t(steps)*vocab_size},
                      {"baseline_ms",elapsed[0][0]+elapsed[0][1]},
                      {"memoized_ms",elapsed[1][0]+elapsed[1][1]},
                      {"baseline_hits_ms",elapsed[0][1]},{"memoized_hits_ms",elapsed[1][1]}}
              << std::endl;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
