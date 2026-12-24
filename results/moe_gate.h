#pragma once

// Micro's single-request split client, decode only.
struct GateCounts {
    int launches,checked,tail_launches,tail_checked;
    int dense_launches,dense_checked;
};
void gate_begin(int mode,int tail,int dense,bool audit);
GateCounts gate_end(int steps);
#ifdef MICRO_GRAPH
GateCounts graph_counts();
void graph_add(const GateCounts &delta);
void graph_stream(void *stream);
#endif
