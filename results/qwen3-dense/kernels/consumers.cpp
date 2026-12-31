#define main micro_cli_main
#include "main.cpp"
#undef main
#include <fstream>

int main(int argc,char **argv) try {
    if (argc!=3) return 2;
    auto cases = nlohmann::json::parse(std::cin);
    std::string path = std::string(argv[2])+"/";
    llama_log_set([](ggml_log_level,const char *,void *) {},nullptr);
    llama_backend_init();
    Weights model(argv[1]);
    if (!model.shape.untied || model.shape.hidden!=4096) return 2;
    Device g;
    g.open(4096);
    CUmodule audit;
    cuda_check(cuModuleLoad(&audit,"out/consumers.cubin"));
    CUfunction observe;
    cuda_check(cuModuleGetFunction(&observe,audit,"observe"));
    auto norm = g.alloc(model.norm.size()*4,model.norm.data());
    constexpr size_t state_bytes = 73*4096*4,ref_bytes = 128*36,result_bytes = 72*11*4;
    auto states = g.alloc(batch*state_bytes),ref = g.alloc(batch*72*ref_bytes);
    auto result = g.alloc(batch*result_bytes),bad = g.alloc(4);
    cuda_check(cuMemsetD32(bad,0,1));
    std::vector<char> input(batch*state_bytes),packed(batch*72*ref_bytes),output(batch*result_bytes);
    std::ifstream raw(path+"states.f32",std::ios::binary),files[72];
    for (int i=0;i<72;++i) files[i].open(path+std::to_string(2*i+2),std::ios::binary);
    for (const auto &r : cases) {
        int length = r.at("steps");
        for (int i=0;i<length;i+=batch) {
            int n = std::min(batch,length-i);
            if (!raw.read(input.data(),n*state_bytes)) throw std::runtime_error("Short state trace");
            for (int j=0;j<72;++j)
                if (!files[j].read(packed.data()+j*n*ref_bytes,n*ref_bytes))
                    throw std::runtime_error("Short packed trace");
            cuda_check(cuMemcpyHtoD(states,input.data(),n*state_bytes));
            cuda_check(cuMemcpyHtoD(ref,packed.data(),72*n*ref_bytes));
            void *args[] = {&states,&norm,&ref,&result,&bad};
            cuda_check(cuLaunchKernel(observe,n,72,1,256,1,1,0,g.stream,args,nullptr));
            cuda_check(cuMemcpyDtoH(output.data(),result,n*result_bytes));
            int errors;
            cuda_check(cuMemcpyDtoH(&errors,bad,4));
            if (errors) throw std::runtime_error("Packed baseline mismatch: "+std::to_string(errors));
            std::cout.write(output.data(),n*result_bytes);
        }
    }
    cuda_check(cuModuleUnload(audit));
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
