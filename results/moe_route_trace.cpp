// Observe copies already required by the local server. Asking the backend
// to break the graph at top-k can disable fusion and change the answer.
#include <ggml-backend.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

#ifdef MICRO_TOP
#include <cuda_runtime_api.h>
#include <cstring>

// Observe b8057's fused top-eight output before its workspace is reused.
// This deliberately synchronizes the diagnostic run, never a timed trial.
extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t stream) {
    static auto launch=reinterpret_cast<decltype(&cudaLaunchKernel)>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    if (!launch) std::abort();
    auto status=launch(fn,grid,block,args,sm,stream);
    if (status!=cudaSuccess || block.x!=32 || block.y!=4 || block.z!=1 || grid.y!=1 || grid.z!=1) return status;
    const char *name;
    if (cudaFuncGetName(&name,fn)!=cudaSuccess) std::abort();
    if (strcmp(name,"_Z13topk_moe_cudaILi128ELb0EEvPKfPfPiS2_iiff15topk_moe_config")) return status;
    int n=*static_cast<const int *>(args[4]);
    int *device;
    memcpy(&device,args[2],sizeof(device));
    if (n<1 || n>128 || *static_cast<const int *>(args[5])!=8 || !device) std::abort();
    int ids[128][8];
    if (cudaMemcpy2DAsync(ids,32,device,512,32,n,cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
        cudaStreamSynchronize(stream)!=cudaSuccess) std::abort();
    for (int t=0;t<n;t++) {
        auto p=ids[t];
        fprintf(stderr,"MICRO_TOP %d %d %d %d %d %d %d %d %d %d\n",
                n,t,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]);
    }
    return status;
}
#endif

extern "C" void ggml_backend_tensor_copy(ggml_tensor *src,ggml_tensor *dst) {
    static auto original=reinterpret_cast<decltype(&ggml_backend_tensor_copy)>(
        dlsym(RTLD_NEXT,"ggml_backend_tensor_copy"));
    if (!original) std::abort();
    original(src,dst);
    int layer;
    if (sscanf(src->name,"ffn_moe_topk-%d",&layer)!=1) return;
    if (layer<0 || layer>=26 || !ggml_backend_buffer_is_host(dst->buffer) ||
            dst->type!=GGML_TYPE_I32 || dst->ne[0]!=8 || dst->nb[0]!=4) std::abort();
    for (int i=0;i<dst->ne[1];i++) {
        auto *ids=reinterpret_cast<const int *>(static_cast<const char *>(dst->data)+i*dst->nb[1]);
        fprintf(stderr,"MICRO_ROUTE %d %d %d %d %d %d %d %d %d\n",
                layer,ids[0],ids[1],ids[2],ids[3],ids[4],ids[5],ids[6],ids[7]);
    }
}
