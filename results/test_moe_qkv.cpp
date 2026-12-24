// Diagnostic only: count adjacent equal quantizations on the b8057
// CUDA path. No GPU work is suppressed. Log identities, not addresses.
#include <cuda_runtime_api.h>
#include <llama.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unordered_map>

namespace {
thread_local bool active=false;
std::unordered_map<const void *,int> names;
int id(const void *p) {
    return names.try_emplace(p,int(names.size())).first->second;
}
template<class T> T arg(void *p) {
    T v;
    memcpy(&v,p,sizeof(v));
    return v;
}
}

extern "C" int32_t llama_decode(llama_context *ctx,llama_batch batch) {
    static auto original=reinterpret_cast<decltype(&llama_decode)>(dlsym(RTLD_NEXT,"llama_decode"));
    if (!original) std::abort();
    active=batch.n_tokens==1;
    auto status=original(ctx,batch);
    active=false;
    return status;
}

extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t s) {
    static auto original=reinterpret_cast<decltype(&cudaLaunchKernel)>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    if (!original) std::abort();
    if (active) {
        const char *name;
        if (cudaFuncGetName(&name,fn)!=cudaSuccess) std::abort();
        fprintf(stderr,"MICRO_QKV %d %u %u %u %s",id(s),grid.x,grid.y,grid.z,name);
        if (!strcmp(name,"_Z13quantize_q8_1PKfPvlllllj5uint3")) {
            fprintf(stderr," %d %d %ld %ld",id(arg<void *>(args[0])),id(arg<void *>(args[1])),
                    arg<long>(args[2]),arg<long>(args[6]));
        }
        if (strstr(name,"_Z13mul_mat_vec_qI")==name &&
            strstr(name,"EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj")) {
            fprintf(stderr," %d %d %d",id(arg<void *>(args[0])),id(arg<void *>(args[1])),id(arg<void *>(args[4])));
        }
        fputc('\n',stderr);
    }
    return original(fn,grid,block,args,sm,s);
}
