#pragma once
struct llama_model;
struct SplitCounts {
    int hot,total,checked,launches,uploads,predicted;
    int groups[9];
};
void split_init(const llama_model *,bool audit,bool decode,bool reserve);
void split_request(int minimum,bool predict);
void split_finish_prompt();
void split_close();
SplitCounts split_counts();
