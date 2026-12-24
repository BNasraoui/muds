#pragma once

// Micro's single-request split client, decode only.
struct GateCounts {
    int launches,checked,tail_launches,tail_checked;
    int dense_launches,dense_checked,cta_launches;
    int qkv_reused,qkv_checked;
};
void gate_begin(int mode,int tail,int dense,bool audit,int cta=0);
GateCounts gate_end(int steps);
#ifdef MICRO_MULTI
int multi_begin(int width);
#ifdef MICRO_ROUTED
int multi_routed_calls();
#endif
#ifdef MICRO_FUSED
int multi_fused_calls();
void moe_fused_run(const void *up,const void *gate,const void *down,
                   const float *input,const int *ids,int width,int id_stride,
                   float *glu_out,float *down_out);
#endif
#endif
#ifdef MICRO_PAGES
// b8057 requests logits for the last prompt position only. Microbatches
// with no output rows end after layer 46's experts and layer 47's KV.
struct PageRoutes {
    int left=0,layer=0,steps=0,score_w=1;
    void prompt(int n) { left=n; layer=steps=0; score_w=1; }
    void score(int w) { score_w=w; }
    int take(int rows) {
        int width=left>128?128:left;
        if (rows!=(left && layer<47?width:left?1:score_w)) return -1;
        int current=layer++;
        if (layer==(left>128?47:48)) {
            layer=0;
            if (left) left-=width;
            else steps+=score_w;
        }
        return current;
    }
    bool finish_decode(int n) const { return !left && !layer && steps==n; }
    bool finish_prompt() const { return finish_decode(0); }
};
void pages_start(const int *slots);
void pages_prompt(int tokens);
void pages_score(int width);
void pages_check(int steps);
#endif
#ifdef MICRO_GRAPH
GateCounts graph_counts();
void graph_add(const GateCounts &delta);
void graph_stream(void *stream);
#endif
