#pragma once

// All checkpoints have eight 128-channel KV heads. The 8B release has
// mixed low-bit projections and a separate Q6_K vocabulary matrix.
struct Shape {
    int hidden, ff, heads, layers;
    bool untied = false;
    int norm_stride() const { return 2 * hidden + 256; }
};
inline constexpr Shape models[] = {
    {1024, 3072, 16, 28},
    {2048, 6144, 16, 28},
    {2560, 9728, 32, 36},
    {4096, 12288, 32, 36, true},
};
