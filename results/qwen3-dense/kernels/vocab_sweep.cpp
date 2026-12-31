// Hold the prefix fixed. Batch position-independent projections, but give
// every alternative a separate one-position attention call at the same depth.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <cstring>

using Json = nlohmann::json;
constexpr int ff8 = 12288, stride8 = ff8/32, qbytes = 40*stride8;
constexpr int layers = 4;
static CUdeviceptr snapshots;
static bool tracing;

extern "C" void __real_micro_project(uint64_t, uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle, uint32_t slot) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    if (tracing && slot%4==3 && slot/4<layers && g.status==CUDA_SUCCESS)
        g.status = cuMemcpyDtoDAsync(snapshots+(slot/4)*batch*qbytes, g.quant, qbytes, g.stream);
    __real_micro_project(handle,slot);
}

static void sweep(Micro &g, Input ids) {
    auto handle = reinterpret_cast<uintptr_t>(&g);
    int input[1+batch] = {g.length};
    std::copy(ids.begin(), ids.end(), input+1);
    cuda_check(cuMemcpyHtoD(g.state,input,4*(1+ids.size())));
    g.count = ids.size();
    g.first = 0;
    micro_embed(handle);
    for (int l=0; l<layers; ++l) {
        micro_rms(handle,2*l,l!=0);
        micro_project(handle,4*l);
        auto q = g.quant, s = g.scratch;
        g.count = 1;
        for (size_t i=0; i<ids.size(); ++i) {
            g.scratch = s+i*6144*4;
            g.quant = q+i*qbytes;
            // Ordered launches overwrite just the current KV slot.
            micro_rotate_cache(handle,l);
            micro_attend(handle,l);
        }
        g.quant = q;
        g.scratch = s;
        g.count = ids.size();
        micro_project(handle,4*l+1);
        micro_rms(handle,2*l+1,1);
        micro_project(handle,4*l+2);
        micro_swiglu(handle);
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoDAsync(snapshots+l*batch*qbytes,g.quant,ids.size()*qbytes,g.stream));
        if (l+1<layers) micro_project(handle,4*l+3);
    }
}

int main(int argc, char **argv) try {
    if (argc<2 || argc>3) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    Micro g(argv[1]);
    if (!model || !g.shape.untied) return 2;
    auto *vocab = llama_model_get_vocab(model.get());
    std::string prefix = argc==3 ? argv[2] : "<|im_start|>user\nExplain the term:";
    g.predict(tokenize(vocab,prefix,1));
    Tokens alternatives;
    for (int id=0; id<llama_vocab_n_tokens(vocab); ++id) {
        if (llama_vocab_get_attr(vocab,id) & LLAMA_TOKEN_ATTR_NORMAL) alternatives.push_back(id);
    }
    if (alternatives.size()<batch) throw std::runtime_error("Expected ordinary tokens");
    std::vector<uint8_t> raw(layers*batch*qbytes), check(qbytes);
    snapshots = g.alloc(raw.size());
    std::vector<std::vector<int>> counts(layers,std::vector<int>(ff8));
    int verified = 0;
    for (size_t start=0; start<alternatives.size(); start+=batch) {
        auto ids = Input(alternatives).subspan(start,std::min<size_t>(batch,alternatives.size()-start));
        sweep(g,ids);
        cuda_check(cuMemcpyDtoH(raw.data(),snapshots,raw.size()));
        if (start==0 || start+batch>=alternatives.size() || start%(batch*256)==0) {
            for (size_t t : {size_t(0),ids.size()/2,ids.size()-1}) {
                int state[] = {g.length,ids[t]};
                cuda_check(cuMemcpyHtoD(g.state,state,sizeof(state)));
                g.count = 1;
                g.first = 0;
                tracing = true;
                auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g),1,g.shape.layers);
                tracing = false;
                cuda_check(g.status);
                if (!ok) return 1;
                for (int l=0; l<layers; ++l) {
                    cuda_check(cuMemcpyDtoH(check.data(),snapshots+l*batch*qbytes,qbytes));
                    if (std::memcmp(check.data(),raw.data()+(l*batch+t)*qbytes,qbytes))
                        throw std::runtime_error("Different from independent one-token forward");
                }
                ++verified;
            }
        }
        for (int l=0; l<layers; ++l)
            for (size_t t=0; t<ids.size(); ++t) {
                auto *x = raw.data()+(l*batch+t)*qbytes+stride8*4;
                for (int j=0; j<8; ++j)
                    for (int b=0; b<stride8; ++b)
                        for (int k=0; k<4; ++k)
                            counts[l][32*b+4*j+k] += x[(j*stride8+b)*4+k]!=0;
            }
    }
    std::cout << Json{{"prefix",prefix},{"tokens",alternatives.size()},
                      {"checked",verified},{"nonzero",counts}} << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
