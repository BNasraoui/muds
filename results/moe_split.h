#pragma once
struct llama_model;
struct SplitCounts { int hot,total,checked; };
void split_init(const llama_model *,bool audit,bool decode);
void split_close();
SplitCounts split_counts();
