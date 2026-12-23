// Separate the cost of the transformer, attention, and full vocabulary
// head on the experimental path. No timing here enters the quality run.
#include "profile8.cpp"
#include "wide.hpp"

// Synthetic verifier-only costs. Alternate rows occupy disjoint slots;
// the serving benchmark still charges the full draft and commit paths.
static void price_spans(Micro &g) {
    if (!wide.tree) throw std::runtime_error("Set TREE to profile forks");
    wide.init_target(g);
    for (int depth:{128,320}) {
        g.rewind(0);
        verify_span(g,Tokens(depth,42),1);
        for (int n=1;n<=16;n++) {
            Tokens input(n);
            for (int i=0;i<n;i++) input[i]=319+i*1153;
            auto measure=[&](bool fork) {
                wide.primary=fork?n-n/3:0;
                wide.fork_at=fork?wide.primary-n/3:0;
                return time_ms(g,[&] {
                    g.rewind(depth);
                    verify_span(g,input,n);
                });
            };
            double linear=measure(false);
            double fork=n>=3?measure(true):0;
            wide.primary=0;
            std::cout<<depth<<" "<<n<<" "<<linear<<" "<<fork<<std::endl;
        }
    }
}

int main(int argc,char **argv) try {
    if (argc<2 || argc>3) return 2;
    wide.configure();
    Micro target(argv[1]);
    if (argc==2) {
        price_spans(target);
        return 0;
    }
    Micro draft(argv[2],true);
    wide.init(target,draft);
    for (auto *engine : {&target,&draft}) {
        auto &g=*engine;
        auto handle=reinterpret_cast<uintptr_t>(&g);
        const int depth=192;
        if (g.adaptive) g.predict(Tokens(depth,42));
        else verify_span(g,Tokens(depth,42),1);
        for (int n : {1,2,4,8,12,16,32,64}) {
            if (g.adaptive && n>2 && n<32) continue;
            int outputs=g.adaptive || n>16 ? 1 : n;
            Tokens input(n,42);
            auto full=time_ms(g,[&] {
                g.rewind(depth);
                if (g.adaptive) g.predict(input);
                else verify_span(g,input,outputs);
            });
            auto head=time_ms(g,[&] {
                g.first=n-outputs;
                __wrap_micro_project(handle,g.weights.size()-1);
            });
            auto body=time_ms(g,[&] {
                g.first=0;
                for (int i=0;i<4*g.shape.layers;i++) {
                    if (i==4*g.shape.layers-3) g.first=n-outputs;
                    __wrap_micro_project(handle,i);
                }
            });
            auto attn=time_ms(g,[&] {
                g.first=0;
                for (int i=0;i<g.shape.layers;i++) __wrap_micro_attend(handle,i);
            });
            std::cout<<(g.adaptive?"draft":"target")<<' '<<n<<" full "<<full<<" projections "<<body
                     <<" head "<<head<<" attention "<<attn<<" ms"<<std::endl;
        }
    }
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
