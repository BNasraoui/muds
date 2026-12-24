// Diagnostic-only LD_PRELOAD probe to ablate MoE experts, channels, or layers
// in-place via llama_context_params::cb_eval without modifying model weights.
#include <llama.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <string>
#include <vector>

namespace {
struct Config {
    std::string mode="noop_glu";
    int param=0;
    float thresh=1.0f;
    std::string mask_path;
    bool active=false;
};
Config cfg;
// Precomputed calibrated channel masks (keep[l][e][c] == 1) and gpu25 residency.
uint8_t cal_mask[48][128][768];
std::string loaded_mask_path;
uint8_t gpu25_mask[26][128];
bool gpu25_loaded=false;
double kept_sum=0.0;
long long kept_count=0;

void dump_stats() {
    if (kept_count>0)
        std::fprintf(stderr,"ABLATE_STATS mode=%s param=%d thresh=%.3f mask=%s avg_kept=%.3f count=%lld\n",
                     cfg.mode.c_str(),cfg.param,cfg.thresh,cfg.mask_path.c_str(),
                     kept_sum/double(kept_count),kept_count);
    std::fflush(stderr);
}

void load_mode() {
    const char *path=std::getenv("MICRO_ABLATE_CTL");
    if (!path) return;
    FILE *f=std::fopen(path,"r");
    if (!f) return;
    char buf[512]{};
    if (std::fgets(buf,sizeof(buf),f)) {
        char m[64]{},mp[256]{};
        int p=0;
        float th=1.0f;
        int n=std::sscanf(buf,"%63s %d %f %255s",m,&p,&th,mp);
        std::string nm=m,nmp=n>=4?mp:"";
        if (!cfg.active || nm!=cfg.mode || p!=cfg.param || th!=cfg.thresh || nmp!=cfg.mask_path) {
            if (cfg.active) dump_stats();
            cfg.mode=nm;
            cfg.param=p;
            cfg.thresh=th;
            cfg.mask_path=nmp;
            cfg.active=true;
            kept_sum=0.0;
            kept_count=0;
        }
    }
    std::fclose(f);
}

void ensure_cal(const char *path) {
    if (!path || !*path) std::abort();
    if (loaded_mask_path==path) return;
    FILE *f=std::fopen(path,"rb");
    if (!f) { std::fprintf(stderr,"Cannot open mask %s\n",path); std::abort(); }
    if (std::fread(cal_mask,1,sizeof(cal_mask),f)!=sizeof(cal_mask)) std::abort();
    std::fclose(f);
    loaded_mask_path=path;
}

void ensure_gpu25(const char *path) {
    if (gpu25_loaded) return;
    FILE *f=std::fopen(path,"rb");
    if (!f) { std::fprintf(stderr,"Cannot open gpu25 %s\n",path); std::abort(); }
    if (std::fread(gpu25_mask,1,sizeof(gpu25_mask),f)!=sizeof(gpu25_mask)) std::abort();
    std::fclose(f);
    gpu25_loaded=true;
}

bool wants_weights() {
    return cfg.mode=="noop_w" || cfg.mode=="topk" || cfg.mode=="mass" ||
           cfg.mode=="gpu25" || cfg.mode=="gpu25_t4" || cfg.mode=="skip_odd";
}

bool wants_glu() {
    return cfg.mode=="noop_glu" || cfg.mode=="dyn_ch" || cfg.mode=="cal_mask";
}

bool cb(ggml_tensor *x,bool ask,void *) {
    if (!cfg.active) load_mode();
    int l=-1;
    if (ask) {
        if (!std::strcmp(x->name,"attn_norm-0") || !std::strcmp(x->name,"inp_embd")) {
            load_mode();
            return false;
        }
        if (wants_weights() && std::sscanf(x->name,"ffn_moe_weights_norm-%d",&l)==1 && l>=0 && l<48)
            return true;
        if (wants_glu() && x->op==GGML_OP_GLU && x->ne[0]==768 && x->ne[1]==8)
            return true;
        return false;
    }

    if (wants_weights() && std::sscanf(x->name,"ffn_moe_weights_norm-%d",&l)==1 && l>=0 && l<48) {
        if (cfg.mode=="noop_w") return true;
        int n_tok=int(x->ne[1]);
        if (x->ne[0]!=8 || x->type!=GGML_TYPE_F32 || !ggml_is_contiguous(x)) return true;
        std::vector<float> w(8*n_tok);
        ggml_backend_tensor_get(x,w.data(),0,w.size()*sizeof(float));

        if (cfg.mode=="skip_odd") {
            if (l%2==1 && l<47) {
                std::fill(w.begin(),w.end(),0.0f);
                ggml_backend_tensor_set(x,w.data(),0,w.size()*sizeof(float));
                kept_sum+=0.0;
                kept_count+=n_tok;
            } else {
                kept_sum+=8.0*n_tok;
                kept_count+=n_tok;
            }
            return true;
        }

        if (cfg.mode=="gpu25" || cfg.mode=="gpu25_t4") {
            // Find the matching topk ids tensor from weights_norm's producer chain?
            // Simpler: ffn_moe_weights_norm = div(weights, sum), where weights = get_rows(probs, ids).
            ggml_tensor *w_raw=x->src[0];
            while (w_raw && w_raw->op!=GGML_OP_GET_ROWS) w_raw=w_raw->src[0];
            ggml_tensor *ids=w_raw?w_raw->src[1]:nullptr;
            if (!ids || ids->type!=GGML_TYPE_I32 || ids->ne[0]!=8) std::abort();
            ensure_gpu25(std::getenv("MICRO_ABLATE_GPU25"));
            for (int t=0;t<n_tok;t++) {
                float *wt=w.data()+8*t;
                int kept=0;
                if (l<26) {
                    int pick[8];
                    ggml_backend_tensor_get(ids,pick,t*ids->nb[1],sizeof(pick));
                    float s=0.0f;
                    for (int j=0;j<8;j++) {
                        if (gpu25_mask[l][pick[j]]) { s+=wt[j]; kept++; }
                        else wt[j]=0.0f;
                    }
                    if (kept==0) {
                        // Fallback: keep top-1 expert so layer doesn't completely vanish.
                        ggml_backend_tensor_get(x,wt,8*t*sizeof(float),8*sizeof(float));
                        int best=0;
                        for (int j=1;j<8;j++) if (wt[j]>wt[best]) best=j;
                        for (int j=0;j<8;j++) wt[j]=(j==best)?1.0f:0.0f;
                        kept=1;
                    } else if (s>0.0f) {
                        for (int j=0;j<8;j++) wt[j]/=s;
                    }
                } else if (cfg.mode=="gpu25_t4") {
                    std::array<int,8> ord{0,1,2,3,4,5,6,7};
                    std::sort(ord.begin(),ord.end(),[&](int a,int b){return wt[a]>wt[b];});
                    float s=0.0f;
                    for (int r=0;r<4;r++) s+=wt[ord[r]];
                    for (int r=4;r<8;r++) wt[ord[r]]=0.0f;
                    if (s>0.0f) for (int r=0;r<4;r++) wt[ord[r]]/=s;
                    kept=4;
                } else {
                    kept=8;
                }
                kept_sum+=kept;
                kept_count++;
            }
            ggml_backend_tensor_set(x,w.data(),0,w.size()*sizeof(float));
            return true;
        }

        for (int t=0;t<n_tok;t++) {
            float *wt=w.data()+8*t;
            std::array<int,8> ord{0,1,2,3,4,5,6,7};
            std::sort(ord.begin(),ord.end(),[&](int a,int b){return wt[a]>wt[b];});
            int k=8;
            if (cfg.mode=="topk") {
                k=std::clamp(cfg.param,1,8);
            } else if (cfg.mode=="mass") {
                float acc=0.0f;
                k=0;
                for (int r=0;r<8;r++) {
                    acc+=wt[ord[r]];
                    k++;
                    if (acc>=cfg.thresh) break;
                }
            }
            float s=0.0f;
            for (int r=0;r<k;r++) s+=wt[ord[r]];
            for (int r=k;r<8;r++) wt[ord[r]]=0.0f;
            if (s>0.0f) for (int r=0;r<k;r++) wt[ord[r]]/=s;
            kept_sum+=k;
            kept_count++;
        }
        ggml_backend_tensor_set(x,w.data(),0,w.size()*sizeof(float));
        return true;
    }

    if (wants_glu() && x->op==GGML_OP_GLU && x->ne[0]==768 && x->ne[1]==8) {
        if (cfg.mode=="noop_glu") return true;
        auto *gate=x->src[0];
        auto *ids=gate->src[2];
        if (!gate || !ids || std::sscanf(gate->src[0]->name,"blk.%d.",&l)!=1 || l<0 || l>=48)
            std::abort();
        int n_tok=int(x->ne[2]);
        std::vector<float> row(8*768);
        if (cfg.mode=="cal_mask") {
            ensure_cal(cfg.mask_path.empty()?std::getenv("MICRO_ABLATE_MASK"):cfg.mask_path.c_str());
            for (int t=0;t<n_tok;t++) {
                int pick[8];
                ggml_backend_tensor_get(ids,pick,t*ids->nb[1],sizeof(pick));
                ggml_backend_tensor_get(x,row.data(),t*x->nb[2],row.size()*sizeof(float));
                for (int j=0;j<8;j++) {
                    const uint8_t *m=cal_mask[l][pick[j]];
                    float *r=row.data()+768*j;
                    int k=0;
                    for (int c=0;c<768;c++) {
                        if (!m[c]) r[c]=0.0f;
                        else k++;
                    }
                    kept_sum+=k;
                    kept_count++;
                }
                ggml_backend_tensor_set(x,row.data(),t*x->nb[2],row.size()*sizeof(float));
            }
        } else if (cfg.mode=="dyn_ch") {
            int keep=std::clamp(cfg.param,1,768);
            std::array<float,768> mags;
            for (int t=0;t<n_tok;t++) {
                ggml_backend_tensor_get(x,row.data(),t*x->nb[2],row.size()*sizeof(float));
                for (int j=0;j<8;j++) {
                    float *r=row.data()+768*j;
                    for (int c=0;c<768;c++) mags[c]=std::fabs(r[c]);
                    std::nth_element(mags.begin(),mags.begin()+(768-keep),mags.end());
                    float cut=mags[768-keep];
                    int k=0;
                    for (int c=0;c<768;c++) {
                        if (std::fabs(r[c])<cut) r[c]=0.0f;
                        else k++;
                    }
                    kept_sum+=k;
                    kept_count++;
                }
                ggml_backend_tensor_set(x,row.data(),t*x->nb[2],row.size()*sizeof(float));
            }
        }
        return true;
    }
    return false;
}
}

extern "C" llama_context *llama_init_from_model(llama_model *model,llama_context_params p) {
    auto next=reinterpret_cast<decltype(&llama_init_from_model)>(dlsym(RTLD_NEXT,"llama_init_from_model"));
    if (!next || p.cb_eval) std::abort();
    load_mode();
    std::atexit(dump_stats);
    p.cb_eval=cb;
    return next(model,p);
}
