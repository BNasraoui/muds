// Exact 8B layout experiment. Permute gate/up rows and down columns at
// load time. Capture a second one-token graph, leaving the first intact.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <cstring>
#include <fstream>

using Json = nlohmann::json;
constexpr int ff8 = 12288, blocks8 = ff8/32, slot8 = 11;
constexpr size_t qbytes = 10*blocks8*4;
using Order = std::vector<uint16_t>;
static CUfunction skip;
static CUdeviceptr recorded;

extern "C" void __real_micro_project(uint64_t, uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle, uint32_t slot) {
    if (!skip || slot != slot8) return __real_micro_project(handle, slot);
    auto &g = *reinterpret_cast<Micro *>(handle);
    auto &m = g.weights[slot];
    if (g.status == CUDA_SUCCESS)
        g.status = cuMemcpyDtoDAsync(recorded, g.quant, qbytes, g.stream);
    g.launch(skip, m.rows/8, 1, 128, m.scales, m.words, g.quant, g.residual);
}

static Matrix gate_up(Micro &g, Matrix m, const Order &order) {
    if (m.rows != 2*ff8 || (m.bits != 4 && m.bits != 5)) throw std::runtime_error("Unexpected gate/up");
    auto rows = [&](CUdeviceptr src, CUdeviceptr dst, int bytes) {
        std::vector<char> from(m.rows*bytes), to(from.size());
        cuda_check(cuMemcpyDtoH(from.data(), src, from.size()));
        for (int r=0; r<m.rows; ++r) {
            int source = (r/ff8)*ff8+order[r%ff8];
            std::memcpy(to.data()+r*bytes, from.data()+source*bytes, bytes);
        }
        cuda_check(cuMemcpyHtoD(dst, to.data(), to.size()));
    };
    const int plane = m.rows*m.blocks;
    auto scales = g.alloc(2*plane);
    auto words = g.alloc(4*m.bits*plane+(m.bits==4 ? plane/2 : 0));
    rows(m.scales, scales, 2*m.blocks);
    for (int j=0; j<m.bits; ++j)
        rows(m.words+j*4*plane, words+j*4*plane, 4*m.blocks);
    if (m.bits==4) rows(m.words+16*plane, words+16*plane, m.blocks/2);
    return {scales,words,m.rows,m.blocks,m.bits};
}

static Matrix down_columns(Micro &g, Matrix m, const Order &order) {
    if (m.blocks!=blocks8 || (m.bits!=5 && m.bits!=6)) throw std::runtime_error("Unexpected down");
    int plane = m.rows*m.blocks;
    std::vector<uint32_t> from(m.bits*plane), to(from.size());
    cuda_check(cuMemcpyDtoH(from.data(), m.words, from.size()*4));
    for (int i=0; i<plane; ++i) {
        for (int j=0; j<32; ++j) {
            int k = order[(i%blocks8)*32+j]%32;
            int lo = (k%4)*8 + (k/16)*4;
            uint32_t v = (from[i+(k%16/4)*plane] >> lo) & 15;
            to[i+(j%16/4)*plane] |= v << ((j%4)*8+(j/16)*4);
            if (m.bits==5) {
                uint32_t neg = (from[i+4*plane] >> ((k%4)*8+k/4)) & 1;
                to[i+4*plane] |= neg << ((j%4)*8+j/4);
            } else {
                uint32_t hi = (from[i+(4+k/16)*plane] >> ((k%4)*8+(k%16/4)*2)) & 3;
                to[i+(4+j/16)*plane] |= hi << ((j%4)*8+(j%16/4)*2);
            }
        }
    }
    m.words = g.alloc(to.size()*4, to.data());
    return m;
}

int main(int argc, char **argv) try {
    if (argc!=4) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    Micro g(argv[1]);
    if (!model || !g.shape.untied) return 2;
    std::ifstream plan(argv[2],std::ios::binary), fixtures(argv[3]);
    Order order(ff8);
    plan.seekg(2*ff8*sizeof(uint16_t));
    if (!plan.read(reinterpret_cast<char *>(order.data()),ff8*sizeof(uint16_t))) return 2;
    int group = g.weights[slot8].bits==6 ? 16 : 32;
    std::vector<int> seen(ff8);
    for (int i=0; i<ff8; ++i)
        if (order[i]/group != i/group || seen[order[i]]++) throw std::runtime_error("Invalid permutation");
    Matrix gate = gate_up(g, g.weights[slot8-1], order);
    Matrix down = down_columns(g, g.weights[slot8], order);
    CUmodule mod;
    cuda_check(cuModuleLoad(&mod, "out/skip.cubin"));
    std::vector<CUfunction> variants{nullptr};
    for (int n : {0,1,2,4}) {
        CUfunction fn;
        auto name = "skip"+std::to_string(down.bits)+"_"+std::to_string(n);
        cuda_check(cuModuleGetFunction(&fn, mod, name.c_str()));
        variants.push_back(fn);
    }
    recorded = g.alloc(qbytes);
    skip = variants.back();
    std::swap(gate,g.weights[slot8-1]);
    std::swap(down,g.weights[slot8]);
    CUgraph graph;
    CUgraphExec alt;
    cuda_check(cuStreamBeginCapture(g.stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g),1,g.shape.layers);
    cuda_check(cuStreamEndCapture(g.stream,&graph));
    cuda_check(g.status);
    if (!ok) return 1;
    cuda_check(cuGraphInstantiate(&alt,graph,0));
    cuda_check(cuGraphDestroy(graph));
    std::swap(gate,g.weights[slot8-1]);
    std::swap(down,g.weights[slot8]);
    skip = nullptr;

    auto tests = Json::parse(fixtures);
    size_t steps = 0;
    for (const auto &test : tests) steps += test["runs"][0]["ids"].size()-1;
    auto inputs = g.alloc(steps*qbytes);
    Vector baseline(vocab_size);
    size_t pos = 0;
    for (const auto &test : tests) {
        std::string prompt = test.at("prompt");
        Tokens ids = test.at("runs")[0].at("ids");
        auto input = tokenize(llama_model_get_vocab(model.get()), "<|im_start|>user\n"+prompt+
                              "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", ids.size());
        g.rewind(0);
        g.predict(input);
        for (size_t t=0; t+1<ids.size(); ++t) {
            g.run({&ids[t],1});
            baseline = g.logits;
            g.rewind(g.length-1);
            std::swap(g.decode,alt);
            auto check = g.run({&ids[t],1});
            std::swap(g.decode,alt);
            if (std::memcmp(baseline.data(),check,vocab_size*4))
                throw std::runtime_error("Changed logits at position "+std::to_string(pos));
            cuda_check(cuMemcpyDtoD(inputs+pos*qbytes,recorded,qbytes));
            ++pos;
        }
    }
    cuda_check(cuGraphExecDestroy(alt));
    CUevent start,stop;
    cuda_check(cuEventCreate(&start,0));
    cuda_check(cuEventCreate(&stop,0));
    auto values = g.alloc(steps*down.rows*4);
    std::vector<float> ref(steps*down.rows), output(ref.size());
    const char *names[] = {"dense","control","check_one","check_two","check_four"};
    Json times;
    for (int trial=0; trial<=5; ++trial) {
        for (int id=0; id<5; ++id) {
            int v = (id+trial)%5;
            cuda_check(cuEventRecord(start,g.stream));
            for (size_t i=0; i<steps; ++i) {
                auto q = inputs+i*qbytes, dst = values+i*down.rows*4;
                if (!v)
                    g.launch(g.projections[down.bits-4][1], down.rows/8,1,128,
                             down.scales,down.words,q,dst,down.blocks,down.rows,down.rows,1);
                else
                    g.launch(variants[v],down.rows/8,1,128,down.scales,down.words,q,dst);
            }
            cuda_check(g.status);
            cuda_check(cuEventRecord(stop,g.stream));
            cuda_check(cuEventSynchronize(stop));
            float ms;
            cuda_check(cuEventElapsedTime(&ms,start,stop));
            if (trial) times[names[v]].push_back(1000*ms/steps);
            else {
                cuda_check(cuMemcpyDtoH(output.data(), values, output.size()*4));
                if (!v) ref=output;
                else if (std::memcmp(ref.data(),output.data(),ref.size()*4))
                    throw std::runtime_error("Projection mismatch");
            }
        }
    }
    cuda_check(cuEventDestroy(start));
    cuda_check(cuEventDestroy(stop));
    cuda_check(cuModuleUnload(mod));
    std::cout << Json{{"model",argv[1]},{"layer",3},{"steps",steps},
                      {"identical_logits",steps*vocab_size},{"microseconds",times}} << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
