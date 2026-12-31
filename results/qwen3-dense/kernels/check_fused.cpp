// Run the same weights and input positions through separate versus
// direct-to-panel quantization, including a partially live final layer.
#include "profile8.cpp"
#include "wide.hpp"
#include <cstring>
#include <random>

int main(int argc,char **argv) try {
    if (argc!=2) return 2;
    wide.configure();
    if (!wide.fuse) throw std::runtime_error("Set FUSE=1");
    Micro g(argv[1]);
    wide.init_target(g);
    size_t checked=0;
    std::mt19937 rng(42);
    for (int n:{1,3,5,7,8,9,11,13,14,15,16,25,47,64,149}) {
        Tokens input(n);
        for (auto &id:input) id=rng()%151000;
        int count=n>32?11:n;
        auto run=[&](bool fuse,Vector &logits) {
            wide.fuse=fuse;
            g.rewind(0);
            verify_span(g,input,count);
            cuda_check(cuMemcpyDtoH(logits.data(),g.scores,logits.size()*4));
        };
        Vector expected(count*vocab_size),actual(expected.size());
        run(false,expected);
        run(true,actual);
        if (std::memcmp(expected.data(),actual.data(),actual.size()*4))
            throw std::runtime_error("Changed logits at width "+std::to_string(n));
        checked+=actual.size();
    }
    std::cout<<checked<<" identical target logits with fused pack\n";
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
