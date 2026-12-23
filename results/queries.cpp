// Last-layer queries for non-predicted positions are never consumed.
// Keep the original projections for decode, verification and comparison.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <cstring>
#include <random>

using Json = nlohmann::json;
constexpr int slot = 140, hidden = 4096, pitch = hidden+2048;
static Matrix kv;
static int end_position,skipped;
static bool poison;

static void project_live(Micro &g,bool predict) {
    const auto &full = g.weights[slot];
    const auto &value = g.tail[slot];
    int n = g.count;
    // The layout remains Q|K|V for each token. Poison omitted Q rows
    // in validation trials to detect any accidental downstream reads.
    if (poison && g.status==CUDA_SUCCESS)
        g.status = cuMemsetD32Async(g.scratch,0x7fc00000,n*pitch,g.stream);
    g.project8(kv,n,pitch,g.scratch+hidden*4);
    if (value.rows) g.project8(value,n,pitch,g.scratch+(hidden+1024)*4);
    if (predict) {
        // Read Q directly from the original bank. Keep the original
        // plane stride, but limit the grid to its first 4096 rows.
        g.launch(g.projections[full.bits-4][1],hidden/8,1,128,full.scales,full.words,
                 g.quant+(n-1)*15360,g.scratch+(n-1)*pitch*4,full.blocks,full.rows,pitch,1);
    }
}

extern "C" void __real_micro_project(uint64_t,uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle,uint32_t id) {
    auto &g = *reinterpret_cast<Micro *>(handle);
    if (id==slot && end_position && g.count>1 && !g.verifying) {
        bool last = g.length+g.count==end_position;
        project_live(g,last);
        skipped += g.count-int(last);
    } else __real_micro_project(handle,id);
}

static Json isolated(Micro &g,int n,bool last) {
    g.count = n;
    g.first = 0;
    int position = 0;
    cuda_check(cuMemcpyHtoD(g.state,&position,4));
    Vector samples[2];
    CUevent start,stop;
    cuda_check(cuEventCreate(&start,0));
    cuda_check(cuEventCreate(&stop,0));
    auto h = reinterpret_cast<uintptr_t>(&g);
    constexpr int repeats = 64;
    for (int r=0;r<=8;++r) {
        for (int i=0;i<2;++i) {
            int live = i^(r%2);
            cuda_check(cuEventRecord(start,g.stream));
            for (int j=0;j<repeats;++j) {
                if (live) project_live(g,last);
                else __real_micro_project(h,slot);
                micro_rotate_cache(h,slot/4);
            }
            cuda_check(g.status);
            cuda_check(cuEventRecord(stop,g.stream));
            cuda_check(cuEventSynchronize(stop));
            float ms;
            cuda_check(cuEventElapsedTime(&ms,start,stop));
            if (r) samples[live].push_back(ms*1000/repeats);
        }
    }
    cuda_check(cuEventDestroy(start));
    cuda_check(cuEventDestroy(stop));
    return {{"n",n},{"predict",last},{"skipped",n-int(last)},
            {"dense_us",samples[0]},{"live_us",samples[1]}};
}

static void read_kv(Micro &g,int n,Vector &data) {
    data.resize(2*1024*n);
    int i=0;
    for (auto bank : {g.keys,g.values})
        for (int h=0;h<8;++h) {
            auto p = bank+35*g.layer_bytes+h*context_len*128*4;
            cuda_check(cuMemcpyDtoH(data.data()+i,p,n*128*4));
            i += n*128;
        }
}

int main(int argc,char **argv) try {
    if (argc!=2) return 2;
    auto cases = Json::parse(std::cin);
    llama_log_set([](ggml_log_level,const char *,void *) {},nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],cfg),llama_model_free);
    Micro g(argv[1]);
    if (!model || !g.shape.untied || g.shape.layers!=36 || g.shape.hidden!=hidden) return 2;
    {
        // Use the original packing code; scratch KV storage is still empty.
        Weights w(argv[1]);
        auto *m = w.matrices.data()+35*7;
        kv = g.tail[slot].rows ? g.upload({m[1]}) : g.upload({m[1],m[2]});
    }
    Json checks = Json::array(),timed = Json::array();
    for (const auto &r : cases) {
        Tokens ids;
        if (r.at("category")=="random") {
            std::mt19937 rng(1070);
            for (int i=0;i<512;++i) ids.push_back(std::uniform_int_distribution<int>(0,151642)(rng));
        } else {
            std::string prompt = r.at("prompt");
            Tokens answer = r.at("ids");
            ids = tokenize(llama_model_get_vocab(model.get()),"<|im_start|>user\n"+prompt+
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",answer.size());
            ids.insert(ids.end(),answer.begin(),answer.end());
        }
        int n = int(ids.size());
        if (n!=r.at("steps") || n+8>context_len) throw std::runtime_error("Wrong query trajectory");
        Vector caches[2],scores[2];
        Tokens picks[2];
        double times[2];
        int omitted = 0;
        for (int round=0;round<2;++round) {
            int live = round^(checks.size()%2);
            g.rewind(0);
            skipped = 0;
            end_position = live ? n : 0;
            poison = live && checks.empty();
            for (auto bank : {g.keys,g.values})
                cuda_check(cuMemsetD32(bank+35*g.layer_bytes,live ? 0x7fc00000 : 0,g.layer_bytes/4));
            auto start = Clock::now();
            picks[live].push_back(g.predict(ids));
            times[live] = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if (live) omitted = skipped;
            read_kv(g,n,caches[live]);
            scores[live].resize(9*vocab_size);
            cuda_check(cuMemcpyDtoH(scores[live].data(),g.scores,4*vocab_size));
            // Leave the hook enabled: speculative verification needs every Q.
            auto verify = g.verify(Input(ids).first(8));
            if (skipped!=omitted && live) throw std::runtime_error("Dropped verifier Q");
            picks[live].insert(picks[live].end(),verify.begin(),verify.end());
            cuda_check(cuMemcpyDtoH(scores[live].data()+vocab_size,g.scores,8*4*vocab_size));
        }
        if (omitted!=n-1 || picks[0]!=picks[1] ||
            std::memcmp(caches[0].data(),caches[1].data(),caches[0].size()*4) ||
            std::memcmp(scores[0].data(),scores[1].data(),scores[0].size()*4))
            throw std::runtime_error("Query elision changed KV, scores or predictions");
        checks.push_back({{"n",n},{"skipped",omitted},{"kv",caches[0].size()},
                          {"logits",scores[0].size()},{"dense_us",times[0]},{"live_us",times[1]}});
    }
    end_position = 0;
    poison = false;
    for (int n : {8,16,32,64}) {
        if (n==64) timed.push_back(isolated(g,n,false));
        timed.push_back(isolated(g,n,true));
    }
    std::cout << Json{{"checks",checks},{"timed",timed}} << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
