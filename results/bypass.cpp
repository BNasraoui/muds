// Replay a suffix of the recorded Micro trajectory. A removed sublayer is
// absent throughout a history; no retained attention sees a stale KV entry.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <array>
#include <bit>
#include <fstream>

using Json = nlohmann::json;
constexpr int hidden = 4096, writes = 72;

struct Trial {
    std::string name;
    std::array<bool,writes> skip{};
    int start = writes;
    int source = -1;
    std::vector<int> coords;
    Json stats = Json::array();
    explicit Trial(const std::string &label,const Json &plan): name(label) {
        if (plan.is_object()) {
            source = plan.at("source");
            coords = plan.at("coords").get<std::vector<int>>();
            if (source!=68 && source!=72) throw std::runtime_error("Expected final layer pair");
            for (int j : coords)
                if (j<0 || j>=hidden) throw std::runtime_error("Bad patch coordinate");
            return;
        }
        for (int i : plan) {
            skip.at(i) = true;
            start = std::min(start,i);
        }
        if (plan.empty()) start = 0;
    }
    void run(Micro &g) const {
        const auto h = reinterpret_cast<uintptr_t>(&g);
        bool pending = false;
        for (int i=start;i<writes;++i) {
            if (skip[i]) continue;
            micro_rms(h,i,pending);
            micro_project(h,2*i);
            if (i%2==0) {
                micro_rotate_cache(h,i/2);
                micro_attend(h,i/2);
            } else micro_swiglu(h);
            micro_project(h,2*i+1);
            pending = true;
        }
        micro_rms(h,writes,pending);
        micro_project(h,2*writes);
        cuda_check(g.status);
    }
};

struct Comparison {
    int count = 0, exact = 0, flips = 0;
    size_t bits_changed = 0;
    double squared = 0, regret = 0;
    void add(const float *a,const float *b) {
        int first = 0,second = 0,changed = 0;
        double error = 0;
        for (int i=0;i<vocab_size;++i) {
            if (a[i]>a[first]) first = i;
            if (b[i]>b[second]) second = i;
            changed += std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);
            double delta = double(a[i])-b[i];
            error += delta*delta;
        }
        if (!std::isfinite(error)) throw std::runtime_error("Nonfinite logits");
        ++count;
        exact += !changed;
        flips += first!=second;
        bits_changed += changed;
        regret += a[first]-a[second];
        squared += error;
    }
    Json json() const {
        return {{"positions",count},{"exact",exact},{"flips",flips},{"changed_logits",bits_changed},
                {"squared_error",squared},{"winner_gap_sum",regret}};
    }
};

int main(int argc,char **argv) try {
    if (argc!=3) return 2;
    const auto request = Json::parse(std::cin);
    std::string dir = std::string(argv[2])+"/";
    std::ifstream states(dir+"states.f32",std::ios::binary),scores(dir+"scores.f32",std::ios::binary);
    states.exceptions(std::ios::failbit|std::ios::badbit);
    scores.exceptions(std::ios::failbit|std::ios::badbit);
    std::vector<Trial> trials;
    for (const auto &[name,plan] : request.at("plans").items()) trials.emplace_back(name,plan);
    llama_log_set([](ggml_log_level,const char *,void *) {},nullptr);
    llama_backend_init();
    Micro g(argv[1]);
    if (!g.shape.untied || g.shape.layers!=36 || g.shape.hidden!=hidden) return 2;
    g.verifying = true;
    g.scores = g.alloc(batch*vocab_size*4);
    Vector x(batch*hidden),patch(batch*hidden),actual(batch*vocab_size),ref;
    size_t base = request.at("fit");
    scores.seekg(base*vocab_size*4);
    for (const auto &r : request.at("cases")) {
        int length = r.at("steps"),input = r.at("input");
        if (length<=0 || length>context_len || input>length || input<1) return 2;
        ref.resize(length*vocab_size);
        scores.read(reinterpret_cast<char *>(ref.data()),ref.size()*4);
        for (auto &trial : trials) {
            Comparison prompt,answer;
            for (int offset=0;offset<length;offset+=batch) {
                int n = std::min(batch,length-offset);
                g.count = n;
                g.first = 0;
                // The embedding is already included in boundary 0. Only
                // the absolute position is needed by RoPE and attention.
                cuda_check(cuMemcpyHtoD(g.state,&offset,4));
                auto load = [&](Vector &data,int boundary) {
                    states.seekg(((base+offset)*(writes+1)+boundary*n)*hidden*4);
                    states.read(reinterpret_cast<char *>(data.data()),n*hidden*4);
                };
                if (trial.source<0) load(x,trial.start);
                else {
                    // Counterfactual: patch only the endpoint, then run
                    // production final RMS, activation packing and LM head.
                    load(x,trial.source==68 ? 72 : 68);
                    if (!trial.coords.empty()) {
                        load(patch,trial.source);
                        for (int t=0;t<n;++t)
                            for (int j : trial.coords) x[t*hidden+j] = patch[t*hidden+j];
                    }
                }
                cuda_check(cuMemcpyHtoD(g.x,x.data(),n*hidden*4));
                trial.run(g);
                cuda_check(cuMemcpyDtoH(actual.data(),g.scores,n*vocab_size*4));
                for (int t=0;t<n;++t) {
                    auto &stats = offset+t<input ? prompt : answer;
                    stats.add(ref.data()+(offset+t)*vocab_size,actual.data()+t*vocab_size);
                }
            }
            if (trial.name=="control" && (prompt.bits_changed || answer.bits_changed))
                throw std::runtime_error("Dense suffix replay changed logits");
            trial.stats.push_back({{"category",r.at("category")},{"prompt",prompt.json()},{"answer",answer.json()}});
        }
        base += length;
    }
    Json result;
    for (auto &trial : trials) result[trial.name] = std::move(trial.stats);
    std::cout << result << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
