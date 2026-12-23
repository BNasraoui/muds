// Compare a conditional one-token gate/up projection with the production
// schedule. Both runs process the same histories, even on the Q5 checkpoint.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <cstring>
#include <bit>

using Json = nlohmann::json;
constexpr int ff = 12288, qsize = 40*(ff/32), half_rows = ff/2;

// Layout shared with screen.cu. Each byte of keep masks one input channel
// in the activation buffer's transposed DP4A order.
struct ScreenPlan {
    int anchor[half_rows], candidate[half_rows], rank[4096], col[64];
    unsigned keep[8][128];
};

struct Trial {
    int layer, slot, width;
    Matrix m;
    CUfunction up, front, certify;
    CUdeviceptr scales, words, temp, mask, bounds, norm, queue, inputs, packed, counts;
    int skipped = 0, padding = 0, zeros = 0;

    Trial(Micro &g, CUmodule mod, const Json &plan, int steps, int k) : width(k) {
        layer = plan.at("layer");
        if (layer < 1 || layer >= g.shape.layers) throw std::runtime_error("Unexpected layer");
        slot = 4*(layer-1)+2;
        m = g.weights[slot];
        if (m.rows != 2*ff || (m.bits != 4 && m.bits != 5))
            throw std::runtime_error("Expected 8B gate/up");
        auto kernel = [&](std::string name) {
            CUfunction fn;
            cuda_check(cuModuleGetFunction(&fn, mod, name.c_str()));
            return fn;
        };
        up = kernel("up"+std::to_string(m.bits));
        front = kernel("front"+std::to_string(m.bits));
        certify = kernel(width ? "certify"+std::to_string(width) : "certify");
        std::vector<int> indices;
        std::vector<unsigned> done(ff/32);
        for (int j : plan.at("anchors")) {
            if (j<0 || j>=ff || ((done[j/32] >> (j%32)) & 1))
                throw std::runtime_error("Bad anchor");
            done[j/32] |= 1u<<(j%32);
            indices.push_back(j);
        }
        for (unsigned group : done)
            if (std::popcount(group)!=16) throw std::runtime_error("Expected 16 anchors per group");
        std::sort(indices.begin(),indices.end());
        int rows = width ? ff : ff+half_rows;
        int plane = m.blocks*rows;
        scales = g.alloc(2*plane);
        words = g.alloc(4*m.bits*plane + (m.bits==4 ? plane/2 : 0));
        temp = g.alloc(4*rows);
        queue = g.alloc((half_rows+1)*4);
        inputs = g.alloc(steps*qsize);
        packed = g.alloc(batch*qsize);
        counts = g.alloc(batch*4);
        auto bound = kernel("bound"+std::to_string(m.bits));
        if (width) {
            ScreenPlan p{};
            std::copy(indices.begin(),indices.end(),p.anchor);
            int n = 0;
            for (int j=0; j<ff; ++j)
                if (!(done[j/32] & (1u<<(j%32)))) p.candidate[n++] = j;
            std::fill_n(p.rank,4096,-1);
            std::memset(p.keep,0xff,sizeof(p.keep));
            for (int i=0; i<width; ++i) {
                int c = plan.at("columns").at(i);
                if (c<0 || c>=4096 || p.rank[c]>=0) throw std::runtime_error("Bad column");
                p.col[i] = c;
                p.rank[c] = i;
                p.keep[c%32/4][c/32] &= ~(255u << (8*(c%4)));
            }
            mask = g.alloc(sizeof(p),&p);
            bounds = g.alloc(half_rows*(16+64*8));
            norm = g.alloc(66*4);
            g.launch(kernel("prepare"),rows,1,128,m.scales,m.words,scales,words,mask,m.bits);
            g.launch(bound,half_rows,1,128,m.scales,m.words,bounds,mask);
        } else {
            auto anchors = g.alloc(indices.size()*4,indices.data());
            mask = g.alloc(done.size()*4,done.data());
            bounds = g.alloc(ff*4);
            norm = g.alloc(4);
            g.launch(kernel("prepare"),rows,1,128,m.scales,m.words,scales,words,anchors,m.bits);
            g.launch(bound,ff,1,128,m.scales,m.words,bounds);
        }
        cuda_check(g.status);
    }
    void project(Micro &g, CUdeviceptr x, CUdeviceptr y, bool conditional) const {
        if (!conditional) {
            g.launch(g.projections[m.bits-4][1],m.rows/8,1,128,
                     m.scales,m.words,x,y,m.blocks,m.rows,m.rows,1);
            return;
        }
        if (width) {
            g.launch(front,ff/8+1,1,128,scales,words,x,temp,norm,queue,mask,width);
            g.launch(certify,half_rows/128,1,128,bounds,norm,mask,temp,y,queue);
            g.launch(up,half_rows/4,1,128,m.scales,m.words,x,y,queue);
        } else {
            g.launch(front,(ff+half_rows)/8+1,1,128,scales,words,x,temp,norm,queue);
            g.launch(certify,ff/256,1,256,bounds,norm,mask,temp,y,queue);
            g.launch(up,half_rows/8,1,128,m.scales,m.words,x,y,queue);
        }
    }
    void compare(Micro &g, int n) {
        std::vector<unsigned char> a(n*qsize), b(n*qsize);
        std::vector<int> active(n);
        cuda_check(cuMemcpyDtoH(a.data(),packed,a.size()));
        cuda_check(cuMemcpyDtoH(b.data(),g.quant,b.size()));
        cuda_check(cuMemcpyDtoH(active.data(),counts,n*4));
        if (a!=b) throw std::runtime_error("Packed activation changed at layer "+std::to_string(layer));
        for (int t=0; t<n; ++t) {
            if (active[t]<0 || active[t]>half_rows) throw std::runtime_error("Invalid queue");
            skipped += half_rows-active[t];
            if (!width) padding += active[t]%2;
            auto start = a.begin()+t*qsize+ff/8;
            zeros += std::count(start,start+ff,0);
        }
    }
    Json benchmark(Micro &g, const std::vector<int> &sample) {
        CUevent start, stop;
        cuda_check(cuEventCreate(&start,0));
        cuda_check(cuEventCreate(&stop,0));
        Vector times[2];
        for (int trial=0; trial<=6; ++trial) {
            for (int i=0; i<2; ++i) {
                int mode = i^(trial%2);
                cuda_check(cuEventRecord(start,g.stream));
                for (int pos : sample) {
                    project(g,inputs+pos*qsize,g.scratch,mode);
                    g.launch(g.swiglu,ff/256,1,256,g.scratch,g.quant);
                }
                cuda_check(g.status);
                cuda_check(cuEventRecord(stop,g.stream));
                cuda_check(cuEventSynchronize(stop));
                float ms;
                cuda_check(cuEventElapsedTime(&ms,start,stop));
                if (trial) times[mode].push_back(1000*ms/sample.size());
            }
        }
        cuda_check(cuEventDestroy(start));
        cuda_check(cuEventDestroy(stop));
        auto median = [](Vector v) {
            std::sort(v.begin(),v.end());
            return (v[2]+v[3])/2;
        };
        return {{"layer",layer},{"zeros",zeros},{"skipped",skipped},{"padding",padding},
                {"gate_rows_skipped",width ? skipped : 0},{"up_rows_skipped",skipped},
                {"dense_us",median(times[0])},{"conditional_us",median(times[1])},
                {"dense_samples",times[0]},{"conditional_samples",times[1]}};
    }
};

static std::vector<Trial> trials;
static int position;
static bool alternate, timing_decode;
#ifdef ROW_BENCH
#include "row_bench.hpp"
#include "subdots.hpp"
#endif
extern "C" void __real_micro_project(uint64_t, uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle, uint32_t slot) {
    auto &g = *reinterpret_cast<Micro *>(handle);
#ifdef ROW_BENCH
    if (alternate && g.count==1) {
        for (const auto &trial : active_down) {
            if (slot==uint32_t(trial.slot)) {
                trial.run(g,g.quant,g.residual);
                return;
            }
        }
        for (const auto &book : active_books) {
            if (slot==uint32_t(book.slot)) {
                book.run(g,g.quant,g.scratch);
                return;
            }
        }
    }
    if (head_trial && alternate && slot==144 && g.count==1) {
        head_trial->run(g,g.quant,g.scores,true);
        return;
    }
#endif
    auto copy = [&](CUdeviceptr dst, CUdeviceptr src, size_t bytes) {
        if (g.status == CUDA_SUCCESS) g.status = cuMemcpyDtoDAsync(dst,src,bytes,g.stream);
    };
    for (auto &test : trials) {
        if (timing_decode) {
            if (alternate && int(slot)==test.slot) {
                test.project(g,g.quant,g.scratch,true);
                return;
            }
            continue;
        }
        if (int(slot)==test.slot) {
            if (!alternate) {
                copy(test.inputs+position*qsize,g.quant,g.count*qsize);
                break;
            }
            for (int t=0; t<g.count; ++t) {
                test.project(g,g.quant+t*qsize,g.scratch+t*2*ff*4,true);
                copy(test.counts+t*4,test.queue,4);
            }
            return;
        }
        if (int(slot)==test.slot+1) {
            if (!alternate) copy(test.packed,g.quant,g.count*qsize);
            else if (g.status == CUDA_SUCCESS) {
                // Never unwind through the Blood FFI.
                try { test.compare(g,g.count); }
                catch (const std::exception &e) {
                    std::cerr << e.what() << '\n';
                    g.status = CUDA_ERROR_UNKNOWN;
                }
            }
            break;
        }
    }
    __real_micro_project(handle,slot);
}

// The ordinary graph was captured in Micro's constructor before any
// trials existed. Capture a second graph with just the winning layers.
static Json decode(Micro &g, const llama_vocab *vocab, const Json &cases) {
    timing_decode = true;
    alternate = true;
    CUgraph graph;
    CUgraphExec other;
    cuda_check(cuStreamBeginCapture(g.stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
    auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g),1,g.shape.layers);
    cuda_check(cuStreamEndCapture(g.stream,&graph));
    cuda_check(g.status);
    if (!ok) throw std::runtime_error("Conditional graph capture failed");
    cuda_check(cuGraphInstantiate(&other,graph,0));
    cuda_check(cuGraphDestroy(graph));
    alternate = false;
    // Pay both first-launch graph uploads before timing either graph.
    int warm = 0;
    for (int i=0; i<2; ++i) {
        g.rewind(0);
        g.predict({&warm,1});
        std::swap(other,g.decode);
    }
    Vector ref(vocab_size);
    int steps = 0;
    double total[2]{};
    Vector differences;
    for (const auto &r : cases) {
        std::string prompt = r.at("prompt");
        auto ids = tokenize(vocab, "<|im_start|>user\n"+prompt+
                            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",9);
        g.rewind(0);
        int id = g.predict(ids);
        for (int t=0; t<8; ++t) {
            int depth = g.length, next = -1;
            double us[2];
            for (int i=0; i<2; ++i) {
                int mode = i^(steps%2);
                g.rewind(depth);
                if (mode) std::swap(other,g.decode);
                auto start = Clock::now();
                int picked = g.predict({&id,1});
                us[mode] = std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                if (mode) std::swap(other,g.decode);
                total[mode] += us[mode];
                auto scores = g.download();
                if (!i) {
                    next = picked;
                    std::copy_n(scores,vocab_size,ref.data());
                } else if (picked!=next || std::memcmp(scores,ref.data(),4*vocab_size)) {
                    throw std::runtime_error("Decode graph mismatch");
                }
            }
            differences.push_back(us[0]-us[1]);
            ++steps;
            id = next;
        }
    }
    cuda_check(cuGraphExecDestroy(other));
    Vector sorted = differences;
    std::sort(sorted.begin(),sorted.end());
    Json used = Json::array();
    for (const auto &trial : trials) used.push_back(trial.layer);
    return {{"layers",used},{"steps",steps},{"verified_logits",size_t(steps)*vocab_size},
            {"dense_us",total[0]/steps},{"conditional_us",total[1]/steps},
            {"paired_savings_us",differences},{"median_saving_us",
                (sorted[(steps-1)/2]+sorted[steps/2])/2}};
}

int main(int argc, char **argv) try {
    if (argc!=2) return 2;
    auto request = Json::parse(std::cin);
    const auto &cases = request.at("cases");
    int steps = 0;
    for (const auto &r : cases) steps += r.at("steps").get<int>();
    if (!steps) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    auto cfg = llama_model_default_params();
    cfg.vocab_only = true;
    cfg.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], cfg), llama_model_free);
    Micro g(argv[1]);
    if (!model || !g.shape.untied) return 2;
    CUmodule mod;
#ifdef ROW_BENCH
    cuda_check(cuModuleLoad(&mod,"out/row_bench.cubin"));
    Json row_result;
    if (request.contains("down_books")) row_result = check_down_books(g,mod,request,llama_model_get_vocab(model.get()));
    else if (request.contains("books")) row_result = check_books(g,mod,request,llama_model_get_vocab(model.get()));
    else if (request.contains("pair_path")) row_result["pairs"] = check_pairs(g,mod,request);
    else row_result["head"] = check_head(g,mod,argv[1],llama_model_get_vocab(model.get()),request);
    cuda_check(cuModuleUnload(mod));
    std::cout << row_result << '\n';
    return 0;
#endif
    int width = request.value("width",0);
    if (width!=0 && width!=32 && width!=64) return 2;
    cuda_check(cuModuleLoad(&mod,width ? "out/screen.cubin" : "out/conditional.cubin"));
    bool replay = request.value("decode",false);
    for (const auto &plan : request.at("plans")) trials.emplace_back(g,mod,plan,replay ? 1 : steps,width);
    if (replay) {
        auto result = decode(g,llama_model_get_vocab(model.get()),cases);
        result["screen_width"] = width;
        std::cout << result << '\n';
        cuda_check(cuModuleUnload(mod));
        return 0;
    }
    // Score every position, using the production causal verification path
    // with enlarged output buffers. Only the trial projections run singly.
    g.verifying = true;
    g.scores = g.alloc(batch*vocab_size*4);
    g.choices = g.alloc(batch*g.candidates*8);
    Vector scores[2] = {Vector(batch*vocab_size),Vector(batch*vocab_size)};
    size_t checked = 0;
    std::vector<int> sample;
    for (const auto &r : cases) {
        std::string prompt = r.at("prompt");
        Tokens answer = r.at("ids");
        auto ids = tokenize(llama_model_get_vocab(model.get()), "<|im_start|>user\n"+prompt+
                            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",answer.size());
        const int first = ids.size()-1;
        ids.insert(ids.end(),answer.begin(),answer.end());
        if (ids.size()!=r.at("steps").get<size_t>()) throw std::runtime_error("Fixture length mismatch");
        for (int i=1; i<int(answer.size()); i+=4) sample.push_back(position+first+i);
        for (int offset=0; offset<int(ids.size()); offset+=batch) {
            int state[1+batch] = {offset};
            g.count = std::min<int>(batch,ids.size()-offset);
            g.first = 0;
            std::copy_n(ids.data()+offset,g.count,state+1);
            size_t bytes = g.count*vocab_size*4;
            for (int mode=0; mode<=1; ++mode) {
                alternate = mode;
                cuda_check(cuMemcpyHtoD(g.state,state,(1+g.count)*4));
                auto ok = micro_forward(reinterpret_cast<uintptr_t>(&g),1,g.shape.layers);
                cuda_check(g.status);
                if (!ok) throw std::runtime_error("Forward failed");
                cuda_check(cuMemcpyDtoH(scores[mode].data(),g.scores,bytes));
            }
            if (std::memcmp(scores[0].data(),scores[1].data(),bytes))
                throw std::runtime_error("Logits changed");
            for (int t=0; t<g.count; ++t) {
                int i = offset+t-first;
                if (i<0 || i>=int(answer.size())) continue;
                if (g.weights[2].bits==4 && argmax(scores[0].data()+t*vocab_size)!=answer[i])
                    throw std::runtime_error("Q4 trajectory mismatch");
                checked += vocab_size;
            }
            position += g.count;
        }
    }
    Json layers = Json::array();
    for (auto &trial : trials) layers.push_back(trial.benchmark(g,sample));
    cuda_check(cuModuleUnload(mod));
    std::cout << Json{{"positions",position},{"verified_logits",checked},{"screen_width",width},
                      {"all_logits",size_t(position)*vocab_size},{"timed_positions",sample.size()},
                      {"checked_bytes",position*qsize*trials.size()},{"layers",layers}} << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
