// Isolated row audit, using the paired full-graph replay in conditional.cpp.
#include <fstream>
#include <string_view>
#include <unordered_map>

static Json decode(Micro &,const llama_vocab *,const Json &);

static CUdeviceptr load_inputs(Micro &g,const Json &request,int slot) {
    struct Group { float scale; int8_t q[32]; };
    struct Token { float scale[384]; int words[8][384],sum[384]; };
    static_assert(sizeof(Group)==36 && sizeof(Token)==qsize);
    int count = request.at("count"), fit = request.at("fit");
    std::ifstream file(request.at("rows").get<std::string>()+"/"+std::to_string(slot),std::ios::binary);
    int groups = slot%4==3 ? 384 : 128;
    file.seekg(size_t(fit)*groups*sizeof(Group));
    std::vector<Token> data(count);
    for (auto &x : data) {
        Group raw[384];
        if (!file.read(reinterpret_cast<char *>(raw),groups*sizeof(Group))) throw std::runtime_error("Bad input trace");
        for (int b=0; b<groups; ++b) {
            x.scale[b] = raw[b].scale;
            for (int j=0; j<8; ++j) std::memcpy(&x.words[j][b],raw[b].q+4*j,4);
            for (auto v : raw[b].q) x.sum[b] += v;
        }
    }
    return g.alloc(count*qsize,data.data());
}

template<class Run> static Json time_rows(Micro &g,Run run) {
    CUevent begin,end;
    cuda_check(cuEventCreate(&begin,0));
    cuda_check(cuEventCreate(&end,0));
    Vector us[2];
    constexpr int repeats = 128;
    for (int r=0; r<=8; ++r) {
        for (int i=0; i<2; ++i) {
            int mode = i^(r%2);
            cuda_check(cuEventRecord(begin,g.stream));
            for (int j=0; j<repeats; ++j) run(mode,23*j);
            cuda_check(g.status);
            cuda_check(cuEventRecord(end,g.stream));
            cuda_check(cuEventSynchronize(end));
            float ms;
            cuda_check(cuEventElapsedTime(&ms,begin,end));
            if (r) us[mode].push_back(ms*1000/repeats);
        }
    }
    cuda_check(cuEventDestroy(begin));
    cuda_check(cuEventDestroy(end));
    auto median = [](Vector v) {
        std::sort(v.begin(),v.end());
        return (v[3]+v[4])/2;
    };
    return {{"dense_samples",us[0]},{"reuse_samples",us[1]},
            {"dense_us",median(us[0])},{"reuse_us",median(us[1])}};
}

struct CompactHead {
    Matrix compact;
    int unique;
    CUdeviceptr map,tmp;
    CUfunction expand;

    CompactHead(Micro &g,CUmodule mod,const char *path) {
        Weights source(path);
        auto tensor = *source.output;
        if (tensor.type!=GGML_TYPE_Q6_K || tensor.ne[1]!=vocab_size) throw std::runtime_error("Expected Q6_K");
        // Hash only narrows the lookup. String-view equality checks all
        // bytes, including both planes, subgroup scales and the FP16 base.
        std::unordered_map<std::string_view,int> seen;
        std::vector<int> index(vocab_size);
        std::vector<char> data;
        data.reserve(ggml_nbytes(&tensor));
        for (int i=0; i<vocab_size; ++i) {
            std::string_view row(static_cast<char *>(tensor.data)+i*tensor.nb[1],tensor.nb[1]);
            auto [it,inserted] = seen.emplace(row,int(seen.size()));
            index[i] = it->second;
            if (inserted) data.insert(data.end(),row.begin(),row.end());
        }
        unique = seen.size();
        tensor.ne[1] = (unique+7)/8*8;
        data.resize(tensor.ne[1]*tensor.nb[1]);
        tensor.data = data.data();
        // Upload uses empty KV as scratch, before the first replay.
        compact = g.upload({&tensor});
        map = g.alloc(index.size()*4,index.data());
        tmp = g.alloc(compact.rows*4);
        cuda_check(cuModuleGetFunction(&expand,mod,"expand_head"));
    }
    void run(Micro &g,CUdeviceptr x,CUdeviceptr y,bool reuse) const {
        const auto &m = reuse ? compact : g.weights.back();
        g.launch(g.projections[2][1],m.rows/8,1,128,m.scales,m.words,x,reuse ? tmp : y,
                 m.blocks,m.rows,m.rows,1);
        if (reuse) g.launch(expand,(vocab_size+255)/256,1,256,tmp,map,y);
    }
};
static const CompactHead *head_trial;

static Json check_pairs(Micro &g,CUmodule mod,const Json &request) {
    int pairs = request.at("pairs"),live = request.at("live_words"),n = request.at("count");
    if (pairs<=0 || pairs>ff || pairs%4 || live<=0 || live>pairs*1024 || n<3000)
        throw std::runtime_error("Bad pair dimensions");
    std::ifstream file(request.at("pair_path").get<std::string>(),std::ios::binary);
    std::vector<unsigned> order(ff*2),header(pairs*128),delta(live);
    for (auto *v : {&order,&header,&delta}) {
        if (!file.read(reinterpret_cast<char *>(v->data()),v->size()*4))
            throw std::runtime_error("Truncated pair plan");
    }
    std::vector<bool> used(2*ff);
    for (int i=0; i<ff; ++i) {
        for (unsigned row : {order[2*i]&65535,order[2*i]>>16}) {
            if (row>=used.size() || used[row]) throw std::runtime_error("Bad pair index");
            used[row] = true;
        }
        if (i<pairs) {
            for (int b=0; b<128; ++b) {
                unsigned h = header[i*128+b];
                if (size_t(order[2*i+1])+(h>>16)+std::popcount(h&255)>delta.size())
                    throw std::runtime_error("Bad delta offset");
            }
        }
    }
    auto ids = g.alloc(order.size()*4,order.data());
    auto meta = g.alloc(header.size()*4,header.data());
    auto stream = g.alloc(delta.size()*4,delta.data());
    auto inputs = load_inputs(g,request,6);
    auto &m = g.weights[6];
    CUfunction kernel;
    cuda_check(cuModuleGetFunction(&kernel,mod,m.bits==4 ? "pairs4" : "pairs5"));
    auto run = [&](int mode,int t) {
        auto x = inputs+t*qsize;
        if (!mode) g.launch(g.projections[m.bits-4][1],m.rows/8,1,128,m.scales,m.words,x,g.scratch,
                            m.blocks,m.rows,m.rows,1);
        else g.launch(kernel,ff/4,1,128,m.scales,m.words,x,g.scratch,ids,meta,stream,pairs,mode==2 ? 1 : 0);
    };
    std::vector<unsigned> a(2*ff),b(2*ff);
    int changed = 0;
    for (int t=0; t<n; ++t) {
        run(0,t);
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(a.data(),g.scratch,a.size()*4));
        run(1,t);
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(b.data(),g.scratch,b.size()*4));
        if (a!=b) throw std::runtime_error("Integer reuse changed FP32 outputs");
        run(2,t);
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(b.data(),g.scratch,b.size()*4));
        for (int j=0; j<pairs; ++j) {
            int child = order[2*j]>>16;
            changed += a[child]!=b[child];
        }
    }
    Json result = time_rows(g,run);
    result["pairs"] = pairs;
    result["saved_words"] = pairs*1024-live;
    result["checked"] = n*ff*2;
    result["late_changes"] = changed;
    result["late_outputs"] = n*pairs;
    result["net_code_bytes"] = pairs*m.bits*512-int((order.size()+header.size()+delta.size())*4);
    return result;
}

static Json check_head(Micro &g,CUmodule mod,const char *path,const llama_vocab *vocab,const Json &request) {
    CompactHead head(g,mod,path);
    auto inputs = load_inputs(g,request,144);
    int n = request.at("count");
    if (n<3000) throw std::runtime_error("Need the challenge trace");
    auto run = [&](bool reuse,int t) {
        head.run(g,inputs+t*qsize,g.scores,reuse);
    };
    Vector a(vocab_size),b(vocab_size);
    for (int t=0; t<n; ++t) {
        run(false,t);
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(a.data(),g.scores,vocab_size*4));
        run(true,t);
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(b.data(),g.scores,vocab_size*4));
        if (std::memcmp(a.data(),b.data(),vocab_size*4)) throw std::runtime_error("Head logit changed");
    }
    Json report = time_rows(g,run);
    report["unique"] = head.unique;
    report["computed"] = head.compact.rows;
    report["checked"] = size_t(n)*vocab_size;
    head_trial = &head;
    report["graph"] = decode(g,vocab,request.at("cases"));
    head_trial = nullptr;
    return report;
}
