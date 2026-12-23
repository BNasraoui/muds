// Capture the first four layers only; compare the packed activations to
// the independent serial challenge trace before doing any bound analysis.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <fstream>

constexpr int ff = 12288, stride = ff/32;
struct Quant8 {
    float scale[stride];
    int8_t v[8][stride][4];
    int sum[stride];
};
struct Trace {
    std::ofstream inputs, outputs, bytes;
    void start(const std::string &base, Weights &model, int l) {
        auto file = [&](const char *suffix) {
            std::ofstream f(base+suffix, std::ios::binary);
            f.exceptions(std::ios::badbit|std::ios::failbit);
            return f;
        };
        inputs = file(".x");
        outputs = file(".gu");
        bytes = file(".i8");
        auto weights = file(".w");
        Vector row(4096);
        for (int i : {4,5}) {
            auto *m = model.matrices[7*l+i];
            auto convert = ggml_get_type_traits(m->type)->to_float;
            for (int r=0; r<ff; ++r) {
                convert(static_cast<char *>(m->data)+r*m->nb[1], row.data(),4096);
                weights.write(reinterpret_cast<char *>(row.data()),4096*4);
            }
        }
    }
    void record(Micro &g, uint64_t h, int l) {
        std::vector<Quant8> q(g.count);
        Vector gu(g.count*2*ff);
        cuda_check(cuMemcpyDtoH(q.data(),g.quant,q.size()*sizeof(Quant8)));
        inputs.write(reinterpret_cast<char *>(q.data()),q.size()*sizeof(Quant8));
        micro_project(h,4*l+2);
        cuda_check(cuMemcpyDtoH(gu.data(),g.scratch,gu.size()*4));
        outputs.write(reinterpret_cast<char *>(gu.data()),gu.size()*4);
        micro_swiglu(h);
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(q.data(),g.quant,q.size()*sizeof(Quant8)));
        for (auto &token : q) {
            char ordered[ff];
            for (int j=0; j<ff; ++j)
                ordered[j] = token.v[j%32/4][j/32][j%4];
            bytes.write(ordered,ff);
        }
    }
};

int main(int argc, char **argv) try {
    if (argc!=3) return 2;
    auto cases = nlohmann::json::parse(std::cin);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    Micro g(argv[1]);
    if (!model || !g.shape.untied) return 2;
    auto h = reinterpret_cast<uintptr_t>(&g);
    Weights weights(argv[1]);
    Trace trace[4];
    for (int l=1; l<=3; ++l)
        trace[l].start(std::string(argv[2])+"-screen"+std::to_string(l+1),weights,l);
    for (const auto &test : cases) {
        std::string prompt = test.at("prompt");
        Tokens answer = test.at("ids");
        auto ids = tokenize(llama_model_get_vocab(model.get()), "<|im_start|>user\n"+prompt+
                            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",answer.size());
        ids.insert(ids.end(),answer.begin(),answer.end());
        for (int offset=0; offset<int(ids.size()); offset+=batch) {
            int state[1+batch] = {offset};
            g.count = std::min<int>(batch,ids.size()-offset);
            std::copy_n(ids.data()+offset,g.count,state+1);
            cuda_check(cuMemcpyHtoD(g.state,state,(1+g.count)*4));
            micro_embed(h);
            for (int l=0; l<=3; ++l) {
                micro_rms(h,2*l,l!=0);
                micro_project(h,4*l);
                micro_rotate_cache(h,l);
                micro_attend(h,l);
                micro_project(h,4*l+1);
                micro_rms(h,2*l+1,1);
                if (l) trace[l].record(g,h,l);
                else {
                    micro_project(h,2);
                    micro_swiglu(h);
                }
                if (l<3) micro_project(h,4*l+3);
                cuda_check(g.status);
            }
        }
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
