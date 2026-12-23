#pragma once

// The long experiment uses the existing 2K runtime kernels, but every
// auxiliary kernel that indexes KV or captured states needs the same pitch.
#ifdef MICRO_LONG
constexpr int cache_positions=2048;
#define CACHE_MODULE(name) "out/long/" name ".cubin"
#else
constexpr int cache_positions=1024;
#define CACHE_MODULE(name) "out/" name ".cubin"
#endif
