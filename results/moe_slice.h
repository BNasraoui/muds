#pragma once
#include <ggml.h>
#include <stdexcept>
#include <string_view>

// Width probe only. Isolate the arithmetic of individual CUDA projections
// while preserving the original batched KV allocation and attention masks.
inline bool slice_projection(const ggml_tensor &node,int mode) {
    if (mode==3 && node.op==GGML_OP_MUL_MAT_ID) return true;
    if (!mode || node.op!=GGML_OP_MUL_MAT) return false;
    std::string_view name=node.src[0]->name;
    if (mode==3 && name=="output.weight") return true;
    if (!name.starts_with("blk.")) return false;
    return name.ends_with(".attn_k.weight") || name.ends_with(".attn_v.weight") ||
           name.ends_with(".attn_q.weight") || (mode>=2 &&
           (name.ends_with(".attn_output.weight") || name.ends_with(".ffn_gate_inp.weight")));
}

// Keep all eight routed pairs together. Router IDs are a view into a
// 128-wide argsort, not a packed array of eight IDs per position.
inline void slice_expert(ggml_tensor &row,ggml_tensor &input,ggml_tensor &ids,int index,int count,int span=1) {
    if (index<0 || span<1 || span>4 || index+span>count || ids.type!=GGML_TYPE_I32 || ids.ne[0]!=8 ||
        ids.ne[1]!=count || ids.ne[2]!=1 || ids.ne[3]!=1 || ids.nb[0]!=4 || ids.nb[1]<32 ||
        row.ne[1]!=8 || (input.ne[1]!=1 && input.ne[1]!=8))
        throw std::runtime_error("Invalid routed slice");
    ids.data=static_cast<char *>(ids.data)+index*ids.nb[1];
    ids.ne[1]=span;
    ids.nb[2]=ids.nb[3]=ids.nb[1]*span;
    for (auto *t:{&row,&input}) {
        if (!t->data || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            t->ne[2]!=count || t->ne[3]!=1)
            throw std::runtime_error("Unexpected routed projection");
        t->data=static_cast<char *>(t->data)+t->nb[2]*index;
        t->ne[2]=span;
        t->nb[3]=t->nb[2]*span;
    }
    row.src[1]=&input;
    row.src[2]=&ids;
}

// Use the sample dimension for independent single-column projections.
// The weight is broadcast; neither activations nor outputs are copied.
inline void sample_columns(ggml_tensor &row,ggml_tensor &input,int count) {
    for (auto *t:{&row,&input}) {
        if (!t->data || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            t->ne[1]!=count || t->ne[2]!=1 || t->ne[3]!=1)
            throw std::runtime_error("Unexpected sample layout");
        t->ne[1]=1;
        t->ne[3]=count;
        t->nb[2]=t->nb[3]=t->nb[1];
    }
    row.src[1]=&input;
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
