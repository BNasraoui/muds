#pragma once
#include <ggml.h>
#include <stdexcept>
#include <string_view>

// Width probe only. Isolate the arithmetic of individual CUDA projections
// while preserving the original batched KV allocation and attention masks.
inline bool slice_projection(const ggml_tensor &node,int mode) {
    if (!mode || node.op!=GGML_OP_MUL_MAT) return false;
    std::string_view name=node.src[0]->name;
    if (!name.starts_with("blk.")) return false;
    return name.ends_with(".attn_k.weight") || name.ends_with(".attn_v.weight") ||
           name.ends_with(".attn_q.weight") || (mode==2 &&
           (name.ends_with(".attn_output.weight") || name.ends_with(".ffn_gate_inp.weight")));
}

inline void slice_column(ggml_tensor &row,ggml_tensor &input,int index,int count) {
    for (auto *t:{&row,&input}) {
        if (index<0 || index>=count || !t->data || t->type!=GGML_TYPE_F32 ||
            !ggml_is_contiguous(t) || t->ne[1]!=count || t->ne[2]!=1 || t->ne[3]!=1)
            throw std::runtime_error("Expected a contiguous projection");
        t->data=static_cast<char *>(t->data)+t->nb[1]*index;
        t->ne[1]=1;
        t->nb[2]=t->nb[3]=t->nb[1];
    }
    row.src[1]=&input;
}
