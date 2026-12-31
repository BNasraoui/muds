// Compare full projection tiles against the shipping reduction, including
// partial batches. The probe runs before changing any production dispatch.
#define main micro_cli_main
#include "main.cpp"
#undef main
#include <random>
#include <cstring>

int main(int argc,char **argv) try {
    if (argc<3) return 2;
    Micro g(argv[1]);
    CUmodule mod;
    cuda_check(cuModuleLoad(&mod,argv[2]));
    auto get = [&](std::string name){
        CUfunction fn;
        cuda_check(cuModuleGetFunction(&fn,mod,name.c_str()));
        return fn;
    };
    struct Q { float scale[384]; int8_t word[8][384][4]; int sum[384]; };
    std::mt19937 rng(1070);
    std::vector<Q> inputs(64);
    for (auto &q : inputs) for (int b=0;b<384;b++) {
        q.scale[b]=(1+rng()%1000)/16384.f;
        for (auto &v : q.word) for (auto &x : v[b]) {
            x = int(rng()%255)-127;
            q.sum[b] += x;
        }
    }
    cuda_check(cuMemcpyHtoD(g.quant,inputs.data(),64*sizeof(Q)));
    auto buf = g.alloc(64*sizeof(Q));
    auto bank = g.alloc(24576ull*128*20);
    auto logits = g.alloc(16ull*vocab_size*4);
    CUevent start,stop;
    cuda_check(cuEventCreate(&start,0));
    cuda_check(cuEventCreate(&stop,0));
    using Json = nlohmann::json;
    std::string line;
    while (std::getline(std::cin,line)) {
        Json spec = Json::parse(line),out;
        int slot=spec.at("slot"),n=spec.at("n"),threads=spec.value("threads",128);
        auto m = g.weights[slot];
        if (slot==144 && n>16) return 2;
        auto dst=slot==144?logits:g.scratch;
        const int r=spec.at("r"),t=spec.at("t");
        auto name=spec.at("name").get<std::string>();
        auto fn=name=="dense" ? nullptr : get(name);
        int grid=m.rows/(r*(threads/32)),tiles=(n+t-1)/t;
        if (spec.value("shared",false)) grid=m.rows/r;
        int strip=spec.value("strip",1);
        if (grid%strip) return 2;
        grid/=strip;
        tiles*=strip;
        if (spec.value("flip",false)) std::swap(grid,tiles);
        auto pack=spec.contains("pack") ? get(spec.at("pack")) : nullptr;
        bool layout=spec.contains("layout");
        if (layout) {
            g.launch(get(spec.at("layout")),m.rows*m.blocks/128,1,128,m.words,bank,m.rows*m.blocks);
            cuda_check(g.status);
        }
        auto run = [&] {
            if (!fn) return g.project8(m,n,m.rows,dst);
            if (pack) g.launch(pack,m.blocks/128,n,128,g.quant,buf,m.blocks);
            g.launch(fn,grid,tiles,threads,m.scales,layout ? bank : m.words,pack ? buf : g.quant,dst,
                     m.blocks,m.rows,m.rows,n);
        };
        Vector ref(n*m.rows),y(ref.size());
        g.project8(m,n,m.rows,dst);
        cuda_check(cuMemcpyDtoH(ref.data(),dst,ref.size()*4));
        cuda_check(cuMemsetD32(dst,0x7fc00000,y.size()));
        run();
        cuda_check(g.status);
        cuda_check(cuMemcpyDtoH(y.data(),dst,y.size()*4));
        if (std::memcmp(y.data(),ref.data(),ref.size()*4)) {
            auto i=std::mismatch(y.begin(),y.end(),ref.begin()).first-y.begin();
            std::cerr<<spec<<" mismatch "<<i<<": "<<y.at(i)<<" vs "<<ref.at(i)<<"\n";
            return 1;
        }
        int regs=0,local=0;
        if (fn) {
            cuda_check(cuFuncGetAttribute(&regs,CU_FUNC_ATTRIBUTE_NUM_REGS,fn));
            cuda_check(cuFuncGetAttribute(&local,CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,fn));
        }
        const int reps=spec.value("reps",8);
        for (int i=0;i<3;i++) {
            cuda_check(cuEventRecord(start,g.stream));
            for (int j=0;j<reps;j++) run();
            cuda_check(g.status);
            cuda_check(cuEventRecord(stop,g.stream));
            cuda_check(cuEventSynchronize(stop));
            float ms;
            cuda_check(cuEventElapsedTime(&ms,start,stop));
            out["us"].push_back(ms*1000/reps);
        }
        out["checked"]=ref.size();
        out["regs"]=regs;
        out["local"]=local;
        out["spec"]=spec;
        std::cout<<out<<std::endl;
    }
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
