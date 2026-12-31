// Compare token-permuted block-draft projections with the original DFlash
// kernels on the same mixed-precision weights and packed activations.
#include "profile8.cpp"
#include "wide.hpp"
#include "flash.hpp"
#include <random>

int main(int argc,char **argv) try {
    if (argc!=3) return 2;
    wide.configure();
    Micro g(argv[1]);
#ifdef MICRO_LONG
    wide.init_target(g);
#endif
    FlashDraft draft(g,argv[2]);
    if (!draft.shuffle) throw std::runtime_error("Set SHUFFLE=1");
#ifdef MICRO_LONG
    if (!draft.half_panel[0][0] || !draft.half_panel[1][0] || !draft.half_panel[0][1])
        throw std::runtime_error("Missing 8-position draft kernels");
#endif
    int panels=wide.panels;
    if (!wide.temp) wide.temp=g.alloc(batch*15360);
    std::mt19937 rng(1070);
    std::vector<unsigned> input(batch*384*10);
    for (auto &word:input) word=rng();
    for (int i=0;i<batch;i++) for (int b=0;b<384;b++)
        input[i*3840+b]=std::bit_cast<unsigned>((1.f+rng()%2048)/8192.f);
    cuda_check(cuMemcpyHtoD(g.quant,input.data(),input.size()*4));
    size_t checked=0;
    if (draft.mapped_panel) {
        Tokens map(19856);
        for (int &id:map) id=rng()%vocab_size;
        map.front()=0;
        map.back()=vocab_size-1;
        cuda_check(cuMemcpyHtoD(draft.index,map.data(),map.size()*4));
        for (int n:{1,7,8,10,15}) {
            Vector expected(n*map.size()),actual(expected.size());
            auto run=[&]{draft.score_rows(map.size(),n);};
            draft.mapped_panel=false;
            auto old=time_ms(g,run);
            cuda_check(cuMemcpyDtoH(expected.data(),g.scores,expected.size()*4));
            cuda_check(cuMemsetD32(g.scores,0x7fc00000,expected.size()));
            draft.mapped_panel=true;
            auto now=time_ms(g,run);
            cuda_check(cuMemcpyDtoH(actual.data(),g.scores,actual.size()*4));
            if (std::memcmp(expected.data(),actual.data(),expected.size()*4))
                throw std::runtime_error("Mapped draft head mismatch");
            checked+=actual.size();
            std::cout<<n<<" mapped: "<<old*1000<<" -> "<<now*1000<<" us\n";
        }
    }
    if (draft.context_panel) {
        for (int n:{1,7,12,15,16,33,64}) {
            Vector features(5*context_len*4096);
            for (auto &v:features) v=float(int(rng()%20001)-10000)/1000;
            cuda_check(cuMemcpyHtoD(feature_buffer,features.data(),features.size()*4));
            int pos=23;
            auto run=[&](bool panel) {
                draft.context_panel=panel;
                draft.rewind(0);
                draft.length=pos;
                g.length=pos+n;
                auto ms=time_ms(g,[&] {
                    draft.length=pos;
                    draft.context();
                });
                std::cout<<n<<" context "<<panel<<": "<<ms*1000<<" us\n";
                Vector kv(2*5*8*n*128);
                size_t offset=0;
                for (auto p:{draft.keys,draft.values}) for (int h=0;h<40;h++) {
                    cuda_check(cuMemcpyDtoH(kv.data()+offset,p+(h*context_len+pos)*128*4,n*128*4));
                    offset+=n*128;
                }
                return kv;
            };
            auto expected=run(false);
            cuda_check(cuMemsetD32(draft.keys,0x7fc00000,5*g.layer_bytes/4));
            cuda_check(cuMemsetD32(draft.values,0x7fc00000,5*g.layer_bytes/4));
            auto actual=run(true);
            if (std::memcmp(expected.data(),actual.data(),actual.size()*4))
                throw std::runtime_error("Draft context KV mismatch");
            checked+=actual.size();
        }
    }
    for (int layer:{0,4}) {
        auto &l=draft.layers[layer];
        for (auto m:{l.qkv,l.up,l.down,l.out}) for (int n:{1,2,3,4,5,6,7,8,15,16}) {
            Vector ref(n*m.rows),actual(n*m.rows);
            auto run=[&]{draft.project(m,n,g.scratch);};
            wide.panels=0;
            draft.shuffle=false;
            double old=time_ms(g,run);
            cuda_check(cuMemcpyDtoH(ref.data(),g.scratch,ref.size()*4));
            cuda_check(cuMemsetD32(g.scratch,0x7fc00000,ref.size()));
            draft.shuffle=true;
            wide.panels=panels;
            double now=time_ms(g,run);
            cuda_check(cuMemcpyDtoH(actual.data(),g.scratch,ref.size()*4));
            if (std::memcmp(actual.data(),ref.data(),ref.size()*4))
                throw std::runtime_error("Changed draft projection");
            checked+=ref.size();
            if (n==8 || n==16) std::cout<<layer<<" "<<n<<" positions "<<m.rows<<" x "<<32*m.blocks<<": "
                                <<1000*old<<" -> "<<1000*now<<" us\n";
        }
    }
#ifdef MICRO_LONG
    if (draft.causal) {
        if (!draft.context_panel || !draft.mapped_panel) throw std::runtime_error("Set both draft panels");
        draft.rewind(0);
        draft.context();
        // The 8- and 16-wide computations take different projection paths.
        // No later mask may influence the seven shared predictions.
        auto prefix=[&](int count) {
            draft.forward_block(count,42,7);
            draft.score_rows(19856,7);
            Vector scores(19856*7);
            cuda_check(g.status);
            cuda_check(cuMemcpyDtoH(scores.data(),g.scores,scores.size()*4));
            return scores;
        };
        auto full=prefix(16),half=prefix(8);
        if (std::memcmp(full.data(),half.data(),full.size()*4) ||
            full.front()==full.back() ||
            !std::all_of(full.begin(),full.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("Causal draft prefix changed");
        checked+=full.size();
        std::cout<<full.size()<<" matching causal draft logits\n";
    }
#endif
    std::cout<<checked<<" bitwise identical draft outputs\n";
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
