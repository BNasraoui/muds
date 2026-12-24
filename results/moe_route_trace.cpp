// Observe copies already required by the local server. Asking the backend
// to break the graph at top-k can disable fusion and change the answer.
#include <ggml-backend.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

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
