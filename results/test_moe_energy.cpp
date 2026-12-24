// Offline calibration only. Observe the full model's eight SwiGLU outputs
// before the down projection. Splitting the graph can change greedy choices.
#include <llama.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace {
float scores[48][128][769];

bool collect(ggml_tensor *x,bool ask,void *) {
    int l=-1;
    if (x->op!=GGML_OP_GLU || std::sscanf(x->name,"ffn_moe_weighted-%d",&l)!=1) return false;
    if (ask) return true;
    auto *gate=x->src[0];
    auto *ids=gate->src[2];
    if (l<0 || l>=48 || !ids || gate->op!=GGML_OP_MUL_MAT_ID ||
        ids->type!=GGML_TYPE_I32 || ids->ne[0]!=8 || ids->ne[1]!=x->ne[2] || ids->nb[0]!=4 ||
        x->type!=GGML_TYPE_F32 || x->ne[0]!=768 || x->ne[1]!=8 || x->ne[3]!=1 ||
        !ggml_is_contiguous(x)) std::abort();
    for (int t=0;t<x->ne[2];t++) {
        int pick[8];
        float row[8][768];
        ggml_backend_tensor_get(ids,pick,t*ids->nb[1],sizeof pick);
        ggml_backend_tensor_get(x,row,t*x->nb[2],sizeof row);
        for (int j=0;j<8;j++) {
            if (pick[j]<0 || pick[j]>=128) std::abort();
            for (int i=0;i<j;i++) if (pick[i]==pick[j]) std::abort();
            auto *dst=scores[l][pick[j]];
            dst[0]++;
            for (int c=0;c<768;c++) dst[c+1]+=row[j][c]*row[j][c];
        }
    }
    return true;
}

void save() {
    auto f=std::fopen(std::getenv("MICRO_ENERGY"),"wbx");
    if (!f || std::fwrite(scores,sizeof scores,1,f)!=1 || std::fclose(f)) std::abort();
}
}

extern "C" llama_context *llama_init_from_model(llama_model *model,llama_context_params p) {
    auto next=reinterpret_cast<decltype(&llama_init_from_model)>(dlsym(RTLD_NEXT,"llama_init_from_model"));
    if (!next || p.cb_eval || !std::getenv("MICRO_ENERGY") || std::atexit(save)) std::abort();
    p.cb_eval=collect;
    return next(model,p);
}
