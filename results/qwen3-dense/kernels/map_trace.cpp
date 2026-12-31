// Observe each input on the actual Blood execution path. Slot 144 is the
// untied LM head, not token_embd. Q/K/V and gate/up share their input.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <cstring>
#include <fstream>
#include <random>

using Json = nlohmann::json;
constexpr int slots = 145, groups = 384;
struct Quant8 {
    float scale[groups];
    int word[8][groups], sum[groups];
};
struct Block {
    float scale;
    int words[8];
};
static_assert(sizeof(Block)==36 && sizeof(Quant8)==15360);
static CUdeviceptr capture;
static int calls;
static bool states;
constexpr int boundaries = 73, hidden = 4096;

extern "C" void __real_micro_project(uint64_t, uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle, uint32_t slot) {
    if (capture) {
        auto &g = *reinterpret_cast<Micro *>(handle);
        if (g.first || slot>=slots || slot!=uint32_t(calls++)) std::abort();
        if (states && !(slot%2) && g.status==CUDA_SUCCESS) {
            const size_t bytes = g.count*hidden*sizeof(float);
            g.status = cuMemcpyDtoDAsync(capture+(slot/2)*bytes,g.x,bytes,g.stream);
        } else if (!states && g.status==CUDA_SUCCESS)
            g.status = cuMemcpyDtoDAsync(capture+slot*g.count*sizeof(Quant8),
                                         g.quant,g.count*sizeof(Quant8),g.stream);
    }
    __real_micro_project(handle, slot);
}

int main(int argc, char **argv) try {
    states = argc==4 && std::string(argv[3])=="--states";
    if (argc!=3 && !states) return 2;
    const auto cases = Json::parse(std::cin);
    const std::string dir = std::string(argv[2])+"/";
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    Weights w(argv[1]);
    if (!model || !w.shape.untied) return 2;
    Json matrices = Json::array();
    for (int i=0; i<=36*7; ++i) {
        auto *m = i==36*7 ? w.output : w.matrices[i];
        auto offset = static_cast<char *>(m->data)-static_cast<char *>(w.mapping.data);
        matrices.push_back({{"name",m->name},{"offset",offset},{"type",ggml_type_name(m->type)},
                            {"rows",m->ne[1]},{"cols",m->ne[0]}});
    }
    Micro g(argv[1]);
    g.verifying = true;
    g.scores = g.alloc(batch*vocab_size*4);
    g.choices = g.alloc(batch*g.candidates*8);
    std::vector<Quant8> raw(batch*slots);
    auto device = g.alloc(raw.size()*sizeof(Quant8));
    std::vector<Block> data(batch*groups);
    std::ofstream files[slots];
    for (int i=0; i<(states ? 2 : slots); ++i) {
        files[i].exceptions(std::ios::badbit|std::ios::failbit);
        files[i].open(dir+(states ? (i ? "scores.f32" : "states.f32") : std::to_string(i)),std::ios::binary);
    }
    Vector scores[2] = {Vector(batch*vocab_size),Vector(batch*vocab_size)}, peaks;
    for (const auto &r : cases) {
        Tokens ids;
        if (r.at("category")=="random") {
            std::mt19937 rng(1070);
            for (int i=0; i<512; ++i) ids.push_back(std::uniform_int_distribution<int>(0,151642)(rng));
        } else {
            std::string prompt = r.at("prompt");
            Tokens answer = r.at("ids");
            ids = tokenize(llama_model_get_vocab(model.get()), "<|im_start|>user\n"+prompt+
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",answer.size());
            ids.insert(ids.end(),answer.begin(),answer.end());
        }
        if (ids.size()!=r.at("steps").get<size_t>() || ids.size()>context_len)
            throw std::runtime_error("Bad trajectory");
        for (int offset=0; offset<int(ids.size()); offset+=batch) {
            int state[1+batch] = {offset};
            int n = std::min<int>(batch,ids.size()-offset);
            std::copy_n(ids.data()+offset,n,state+1);
            for (int mode=0; mode<2; ++mode) {
                g.count = n;
                g.first = calls = 0;
                capture = mode ? device : 0;
                cuda_check(cuMemcpyHtoD(g.state,state,(1+n)*4));
                auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g),1,g.shape.layers);
                capture = 0;
                cuda_check(g.status);
                if (!ok || (mode && calls!=slots)) throw std::runtime_error("Incomplete capture");
                cuda_check(cuMemcpyDtoH(scores[mode].data(),g.scores,n*vocab_size*4));
            }
            if (std::memcmp(scores[0].data(),scores[1].data(),n*vocab_size*4))
                throw std::runtime_error("Trace changed logits");
            for (int t=0; t<n; ++t) {
                auto *row = scores[0].data()+t*vocab_size;
                peaks.push_back(row[argmax(row)]);
            }
            if (states) {
                static_assert(boundaries*hidden*4<=slots*sizeof(Quant8));
                size_t bytes = n*boundaries*hidden*4;
                cuda_check(cuMemcpyDtoH(raw.data(),device,bytes));
                files[0].write(reinterpret_cast<char *>(raw.data()),bytes);
                files[1].write(reinterpret_cast<char *>(scores[0].data()),n*vocab_size*4);
                continue;
            }
            cuda_check(cuMemcpyDtoH(raw.data(),device,slots*n*sizeof(Quant8)));
            for (int s=0; s<slots; ++s) {
                int blocks = g.weights[s].blocks;
                if (blocks!=(s%4==3 ? 384 : 128)) throw std::runtime_error("Unexpected input size");
                for (int t=0; t<n; ++t) {
                    const auto &q = raw[s*n+t];
                    for (int b=0; b<blocks; ++b) {
                        auto &p = data[t*blocks+b];
                        p.scale = q.scale[b];
                        for (int j=0; j<8; ++j) p.words[j] = q.word[j][b];
                    }
                }
                files[s].write(reinterpret_cast<char *>(data.data()),n*blocks*sizeof(Block));
            }
        }
    }
    for (auto &f : files) f.close();
    std::cout << Json{{"weights",matrices},{"max_logits",peaks},
                      {"checked_logits",peaks.size()*vocab_size}} << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
