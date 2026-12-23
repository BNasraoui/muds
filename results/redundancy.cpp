// Link with --wrap=micro_project to sample the real Blood schedule. The
// ordinary decode graph is captured before sampling is enabled.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <bit>
#include <cstring>
#include <unordered_set>

using Json = nlohmann::json;
constexpr int stride8 = 12288/32, hidden8 = 4096, slots8 = 145;
struct Quant8 {
    float scale[stride8];
    uint32_t word[8][stride8];
    int sum[stride8];
};
struct Trace {
    Quant8 inputs[slots8];
    float before[72][hidden8], delta[72][hidden8], after[72][hidden8];
};
static CUdeviceptr trace;
static int calls;

extern "C" void __real_micro_project(uint64_t, uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle, uint32_t slot) {
    if (!trace) return __real_micro_project(handle, slot);
    auto &g = *reinterpret_cast<Micro *>(handle);
    auto save = [&](size_t offset, CUdeviceptr src, size_t bytes) {
        if (g.status == CUDA_SUCCESS)
            g.status = cuMemcpyDtoDAsync(trace+offset, src, bytes, g.stream);
    };
    if (slot != uint32_t(calls++) || slot >= slots8 || g.count != 1) std::abort();
    save(offsetof(Trace,inputs)+slot*sizeof(Quant8), g.quant, sizeof(Quant8));
    constexpr size_t row = sizeof(float)*hidden8;
    // The next RMS kernel has just added the preceding projection to x.
    if (slot && !(slot%2)) save(offsetof(Trace,after)+(slot/2-1)*row, g.x, row);
    __real_micro_project(handle, slot);
    if (slot%2) {
        save(offsetof(Trace,before)+slot/2*row, g.x, row);
        save(offsetof(Trace,delta)+slot/2*row, g.residual, row);
    }
}

struct Stats {
    int blocks=0, zeros=0, zero_words=0, zero_pairs=0, zero_blocks=0;
    int compared=0, same_values=0, same_ints=0, same_words=0, same_blocks=0;
    int same_vectors=0, seen_vectors=0, updates=0, rounded=0, zero_delta=0;
    std::unordered_set<std::string> seen;

    void sample(const Trace &now, const Trace *prev, int slot, int n) {
        const auto &x = now.inputs[slot];
        const auto &y = prev ? prev->inputs[slot] : x;
        blocks += n;
        if (prev) compared += n;
        bool all = true;
        for (int b=0; b<n; ++b) {
            bool zero = true, same = x.scale[b] == y.scale[b];
            for (int j=0; j<8; ++j) {
                uint32_t a = x.word[j][b], old = y.word[j][b];
                zero &= !a;
                zero_words += !a;
                // Q4/Q5 store two groups of four channels in each word.
                if (j<4) zero_pairs += !(a | x.word[j+4][b]);
                same &= a == old;
                same_words += prev && a == old;
                for (int k=0; k<32; k+=8) {
                    int8_t v = int8_t(a >> k), w = int8_t(old >> k);
                    zeros += v == 0;
                    same_ints += prev && v == w;
                    same_values += prev && v*x.scale[b] == w*y.scale[b];
                }
            }
            zero_blocks += zero;
            same_blocks += prev && same;
            all &= same;
        }
        same_vectors += prev && all;
        // Include the scales, ignore padded columns, compare bytes on hash hits.
        std::string key(reinterpret_cast<const char *>(x.scale), n*4);
        for (const auto &plane : x.word) key.append(reinterpret_cast<const char *>(plane), n*4);
        seen_vectors += !seen.insert(std::move(key)).second;
        if (slot%2) {
            int r = slot/2;
            for (int i=0; i<hidden8; ++i) {
                float a = now.before[r][i], d = now.delta[r][i], c = now.after[r][i];
                if (!std::isfinite(c) || a+d != c) throw std::runtime_error("Residual capture mismatch");
                ++updates;
                zero_delta += d == 0;
                rounded += d != 0 && std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(c);
            }
        }
    }
    Json report() const {
        return {{"blocks",blocks},{"zeros",zeros},{"zero_words",zero_words},
                {"zero_pairs",zero_pairs},{"zero_blocks",zero_blocks},{"compared",compared},
                {"same_values",same_values},{"same_ints",same_ints},{"same_words",same_words},
                {"same_blocks",same_blocks},{"same_vectors",same_vectors},{"seen_vectors",seen_vectors},
                {"updates",updates},{"rounded",rounded},{"zero_delta",zero_delta}};
    }
};

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    Json cases = Json::parse(std::cin), reports = Json::array();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    if (!model) throw std::runtime_error("Cannot load vocabulary");
    Micro g(argv[1]);
    if (g.shape.hidden != hidden8) throw std::runtime_error("Expected Qwen3-8B");
    auto device = g.alloc(sizeof(Trace));
    auto now = std::make_unique<Trace>(), prev = std::make_unique<Trace>();
    for (const auto &test : cases) {
        std::string prompt = test.at("prompt");
        Tokens ids = test.at("ids");
        auto input = tokenize(llama_model_get_vocab(model.get()), "<|im_start|>user\n"+prompt+
                              "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", ids.size());
        g.rewind(0);
        if (g.predict(input) != ids.at(0)) throw std::runtime_error("Initial token mismatch");
        std::vector<Stats> stats(slots8);
        Vector sampled(vocab_size);
        for (size_t t=0; t+1<ids.size(); ++t) {
            int state[] = {g.length, ids[t]};
            cuda_check(cuMemcpyHtoD(g.state, state, sizeof(state)));
            calls = 0;
            g.count = 1;
            g.first = 0;
            trace = device;
            auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g), 1, g.shape.layers);
            trace = 0;
            cuda_check(g.status);
            if (!ok || calls != slots8) throw std::runtime_error("Incomplete trace");
            cuda_check(cuMemcpyDtoH(now.get(), device, sizeof(Trace)));
            cuda_check(cuMemcpyDtoH(sampled.data(), g.scores, vocab_size*4));
            // Reprocess the same position with the original graph, replacing
            // its KV entry. The instrumented pass never advances g.length.
            auto original = g.run({&ids[t],1});
            if (g.token != ids[t+1] || std::memcmp(original, sampled.data(), vocab_size*4))
                throw std::runtime_error("Greedy token or logit bits changed");
            for (int s=0; s<slots8; ++s)
                stats[s].sample(*now, t ? prev.get() : nullptr, s, g.weights[s].blocks);
            prev.swap(now);
        }
        Json slots = Json::array();
        for (auto &s : stats) slots.push_back(s.report());
        reports.push_back({{"prompt",prompt},{"verified_logits",(ids.size()-1)*vocab_size},
                           {"slots",std::move(slots)}});
        std::cerr << prompt.substr(0,24) << " checked\n";
    }
    std::cout << reports.dump(1) << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
