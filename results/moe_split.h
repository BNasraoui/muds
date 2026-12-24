#pragma once
#include <string>
struct llama_model;
struct SplitCounts {
    int hot,total,checked,launches,uploads,predicted;
    int groups[9];
    int down_total,down_hot,down_predicted,down_uploads,down_launches,down_checked;
    int paired,quads,singles,zero_tiles[4];
    int pruned_rows;
};
void split_init(const llama_model *,bool audit,bool decode,bool reserve,bool down);
void split_request(int minimum,bool predict,const std::string &down,int cpu,bool neurons);
void split_drafting(bool enabled);
SplitCounts split_draft_counts();
void split_finish_prompt();
void split_close();
SplitCounts split_counts();
