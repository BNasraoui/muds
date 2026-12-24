#pragma once

// Micro's single-request split client, decode only.
struct GateCounts {
    int launches,checked,tail_launches,tail_checked;
};
void gate_begin(int mode,int tail,bool audit);
GateCounts gate_end(int steps);
