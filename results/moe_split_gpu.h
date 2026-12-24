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
constexpr int max_down_jobs=128*8; // one job per routed expert, even with more resident slots
struct DownJob {
    alignas(16) unsigned char input[3*292];
    int slot;
};
struct DownBatch { DownJob jobs[max_down_jobs]; };
SplitGPU *split_create(int slots,bool down=false,int down_slots=6);
bool split_uses_planes(const SplitGPU *);
int split_result_bytes(const SplitGPU *);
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
#ifdef MICRO_WHOLE
void whole_inspect(SplitGPU *,const float *pairs,int count,float *activated);
// Jobs [2*j,2*j+1] give gate and up for input 0; [16+j] gives down.
void whole_start(SplitGPU *,int layer,int count,bool audit=false);
const float *whole_audit_pairs(SplitGPU *);
#endif
