#pragma once

// Micro's single-request split client, decode only.
struct GateCounts {
    int launches,checked;
};
void gate_begin(int mode,bool audit);
GateCounts gate_end(int steps);
