#pragma once
#include <ggml-backend.h>
#include <cstring>

// Pointer equality alone is insufficient when KV views grow in place.
struct GraphLayout {
    const void *data,*buffer;
    ggml_type type;
    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];

    explicit GraphLayout(const ggml_tensor &t):data(t.data),buffer(t.buffer),type(t.type) {
        memcpy(ne,t.ne,sizeof ne);
        memcpy(nb,t.nb,sizeof nb);
    }
    bool matches(const ggml_tensor &t) const {
        return data==t.data && buffer==t.buffer && type==t.type &&
               !memcmp(ne,t.ne,sizeof ne) && !memcmp(nb,t.nb,sizeof nb);
    }
};

struct GraphNode {
    ggml_tensor op;
    GraphLayout inputs[4];
    static const ggml_tensor &input(const ggml_tensor &t,int i) {
        static const ggml_tensor empty{};
        return t.src[i]?*t.src[i]:empty;
    }
    explicit GraphNode(const ggml_tensor &t):op(t),
        inputs{GraphLayout(input(t,0)),GraphLayout(input(t,1)),GraphLayout(input(t,2)),GraphLayout(input(t,3))} {}
    bool matches(const ggml_tensor &t) const {
        if (op.op!=t.op || op.flags!=t.flags || op.view_offs!=t.view_offs || op.extra!=t.extra ||
                !GraphLayout(op).matches(t) || memcmp(op.op_params,t.op_params,sizeof op.op_params) ||
                memcmp(op.src,t.src,sizeof op.src)) return false;
        for (int i=0;i<4;i++) if (t.src[i] && !inputs[i].matches(*t.src[i])) return false;
        for (int i=4;i<GGML_MAX_SRC;i++) if (t.src[i]) return false;
        return true;
    }
};

struct ReplayStats { int eager,captured,replayed,compared; };
void graph_begin(int mode,int compare);
ReplayStats graph_end(int steps);
ggml_status graph_submit(ggml_backend_t,ggml_cgraph *,decltype(&ggml_backend_graph_compute_async));
