#pragma once

struct SplitGPU;
struct SplitJob { int slot,token; };
struct SplitBatch {
    SplitJob jobs[128*8];
    alignas(16) unsigned char input[128][8*292]; // 8 Q8_K blocks per activation
};
SplitGPU *split_create(int slots);
void split_upload(SplitGPU *,int slot,const void *matrix);
void split_prefetch(SplitGPU *,int first,const void *const *matrices,int count);
void split_wait(SplitGPU *);
SplitBatch *split_batch(SplitGPU *);
void split_start(SplitGPU *,int tokens,int jobs);
const float *split_finish(SplitGPU *);
void split_destroy(SplitGPU *);
