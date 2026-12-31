#pragma once
#include <string>
#include <cstdint>
struct llama_model;
struct SplitCounts {
    int hot,total,checked,launches,uploads,predicted;
    int groups[9];
    int down_total,down_hot,down_predicted,down_uploads,down_launches,down_checked;
    int paired,triples,quads,singles,offset_jobs,bias_jobs,zero_tiles[4];
    int pruned_rows;
    int workers,graphs;
    int early_hits,pair_changes,down_changes;
    int q4[3],q4_triples;
    int merged,merge_checked;
    int bridged,bridge_checked;
    int64_t first_ns,gaps_ns,graphs_ns,tail_ns,sample_ns;
};
void split_init(const llama_model *,bool audit,bool decode,bool reserve,bool down,int elastic);
int split_fixed_pairs();
int split_fixed_down();
#ifdef MICRO_JOINED
int split_capacity();
#endif
void split_execution(int tile,int balance,bool timeline,int q4);
void split_greedy(int vocab);
void split_merge(int mode,int bridge);
int split_token();
#ifdef MICRO_WIDTH
void split_score(int *choices,int width);
#ifdef MICRO_SLICE
int split_slice(int mode,int width);
int split_submissions();
#endif
#endif
void split_step();
void split_decoded();
void split_sampled();
void split_request(int minimum,bool predict,const std::string &down,int cpu,bool neurons,int reuse);
void split_drafting(bool enabled);
SplitCounts split_draft_counts();
void split_finish_prompt();
void split_close();
SplitCounts split_counts();
