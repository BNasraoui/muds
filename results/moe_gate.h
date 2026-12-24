#pragma once

// Micro's single-request split client, decode only.
struct GateCounts {
    int launches,checked,tail_launches,tail_checked;
    int dense_launches,dense_checked,cta_launches;
};
void gate_begin(int mode,int tail,int dense,bool audit,int cta=0);
GateCounts gate_end(int steps);
#ifdef MICRO_PAGES
void pages_start(const int *slots);
void pages_check(int steps);
#endif
#ifdef MICRO_GRAPH
GateCounts graph_counts();
void graph_add(const GateCounts &delta);
void graph_stream(void *stream);
#endif
