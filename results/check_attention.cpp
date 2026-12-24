#define main micro_cli_main
#include "main.cpp"
#undef main
#include <random>
#include <cstring>

int main(int argc,char **argv) try {
    if (argc!=3) return 2;
    Micro g(argv[1]);
    CUmodule mod;
    cuda_check(cuModuleLoad(&mod,argv[2]));
    std::mt19937 rng(1070);
    for (auto ptr : {g.scratch,g.keys,g.values}) {
        Vector data(ptr==g.scratch?64*(g.shape.heads*128+2048):g.layer_bytes/4);
        for (auto &x:data) x=std::normal_distribution<float>()(rng);
        cuda_check(cuMemcpyHtoD(ptr,data.data(),data.size()*4));
    }
    auto handle=reinterpret_cast<uintptr_t>(&g);
    int stride=g.shape.ff/32,words=g.shape.heads*4,fields=g.shape.untied?10:9;
    size_t bytes=64*stride*fields*4,checked=0;
    std::vector<int> expected(bytes/4),actual(bytes/4);
    CUevent start,stop;
    cuda_check(cuEventCreate(&start,0));
    cuda_check(cuEventCreate(&stop,0));
    for (auto [past,n,first] : {std::tuple{0,64,0},{192,64,0},{251,13,2},{192,8,0},
                                {127,2,0},{380,1,0},{960,64,0},{960,64,63}
#ifdef MICRO_LONG
                                ,{511,16,0},{769,11,3},{1019,13,0},{1483,64,0},
                                {1913,16,0},{1984,64,0},{1984,64,59},{2047,1,0}
#endif
                                }) {
        cuda_check(cuMemcpyHtoD(g.state,&past,4));
        g.first=first;
        g.count=n;
        micro_attend(handle,0);
        cuda_check(cuMemcpyDtoH(expected.data(),g.quant,bytes));
        std::cout<<g.shape.hidden<<" "<<past<<'+'<<n<<'-'<<first;
#ifdef MICRO_LONG
        for (int tile : {0,2,42,44}) {
#else
        for (int tile : {0,1,2,4,12,14,22,24,32,34}) {
#endif
            CUfunction fn=nullptr;
            if (tile>=10 && tile<40 && past+n>512) continue;
            int group=tile%10;
            if (tile) cuda_check(cuModuleGetFunction(&fn,mod,("block_"+std::to_string(tile)).c_str()));
            auto call=[&] {
                if (!tile) micro_attend(handle,0);
                else g.launch(fn,g.shape.heads,(n-first+group-1)/group,256,g.state,g.scratch,
                              g.keys,g.values,g.quant,first,n);
            };
            cuda_check(cuMemsetD32(g.quant,0xcdcdcdcd,bytes/4));
            call();
            cuda_check(g.status);
            cuda_check(cuMemcpyDtoH(actual.data(),g.quant,bytes));
            for (int j=0;j<fields*(n-first);j++) {
                if (std::memcmp(&expected[j*stride],&actual[j*stride],words*4)) {
                    std::cerr<<" mismatched field "<<j<<" tile "<<tile<<'\n';
                    return 1;
                }
                checked+=words;
            }
            Vector samples;
            for (int i=0;i<5;i++) {
                cuda_check(cuEventRecord(start,g.stream));
                for (int j=0;j<25;j++) call();
                cuda_check(cuEventRecord(stop,g.stream));
                cuda_check(cuEventSynchronize(stop));
                float ms;
                cuda_check(cuEventElapsedTime(&ms,start,stop));
                samples.push_back(ms*40);
            }
            std::sort(samples.begin(),samples.end());
            std::cout<<" "<<samples[2];
        }
        std::cout<<std::endl;
    }
    std::cout<<checked<<" packed words bitwise equal\n";
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
