#pragma once

struct SplitGPU;
struct SplitBridge {
    float norm[128*2048],weights[128*8],merged[128*2048];
    int ids[128*128];
};
SplitBridge *split_bridge(SplitGPU *);
struct SplitJob { int slot,token; };
struct SplitBatch {
    SplitJob jobs[128*8];
    alignas(16) unsigned char input[128][8*292]; // 8 Q8_K blocks per activation
};
constexpr int down_slots=6; // three fixed and three prompt-local per host layer
struct DownJob {
    alignas(16) unsigned char input[3*292];
    int slot;
};
struct DownBatch { DownJob jobs[128*down_slots]; };
SplitGPU *split_create(int slots,bool down=false);
DownBatch *down_batch(SplitGPU *);
void down_upload(SplitGPU *,int layer,int first,const void *const *matrices,int count,bool overlap=false);
void down_start(SplitGPU *,int layer,int jobs,bool wait_upload);
void down_wait(SplitGPU *);
void split_upload(SplitGPU *,int slot,const void *matrix);
void split_prefetch(SplitGPU *,int first,const void *const *matrices,int count);
void split_wait(SplitGPU *);
void refresh_reserve(SplitGPU *);
void refresh_pair(SplitGPU *,int first,const void *const *pair);
void refresh_down(SplitGPU *,int layer,int slot,const void *matrix);
void refresh_commit(SplitGPU *);
SplitBatch *split_batch(SplitGPU *);
void split_start(SplitGPU *,int tokens,int jobs,bool wait_upload=false);
const float *split_finish(SplitGPU *);
int split_argmax(SplitGPU *,const float *logits,int n);
void split_destroy(SplitGPU *);
