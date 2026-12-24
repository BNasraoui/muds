#include "moe_slice.h"
#include <cassert>

int main() {
    ggml_tensor x{},weight{},out{};
    float input[2*2048]{},output[2*2048]{};
    auto init=[](ggml_tensor &t,float *data,int n) {
        t.type=GGML_TYPE_F32;
        t.data=data;
        t.ne[0]=n; t.ne[1]=2; t.ne[2]=t.ne[3]=1;
        t.nb[0]=4; t.nb[1]=4*n; t.nb[2]=t.nb[3]=8*n;
    };
    init(x,input,2048);
    init(out,output,512);
    out.op=GGML_OP_MUL_MAT;
    out.src[0]=&weight;
    out.src[1]=&x;
    ggml_set_name(&weight,"blk.3.attn_k.weight");
    assert(slice_projection(out,1));
    ggml_tensor row=out,activation=x;
    slice_column(row,activation,1,2);
    assert(row.data==output+512 && row.src[1]->data==input+2048);
    assert(row.ne[1]==1 && ggml_is_contiguous(&row) && ggml_is_contiguous(&activation));
    assert(out.ne[1]==2 && x.ne[1]==2 && out.src[1]==&x);
    ggml_set_name(&weight,"blk.3.ffn_gate_inp.weight");
    assert(!slice_projection(out,1) && slice_projection(out,2));
    ggml_set_name(&weight,"blk.3.ffn_gate_exps.weight");
    assert(!slice_projection(out,2));
    ggml_set_name(&weight,"output.weight");
    assert(!slice_projection(out,2));
    assert(slice_projection(out,3));
    ggml_tensor ids{},routed{};
    int32_t choices[256]{};
    ids.type=GGML_TYPE_I32;
    ids.data=choices;
    ids.ne[0]=8; ids.ne[1]=2; ids.ne[2]=ids.ne[3]=1;
    ids.nb[0]=4; ids.nb[1]=128*4;
    x.ne[1]=1;
    x.ne[2]=2;
    x.nb[2]=x.nb[1];
    routed=x;
    routed.ne[0]=256; routed.ne[1]=8; routed.nb[1]=256*4;
    routed.data=output;
    routed.src[1]=&x;
    routed.src[2]=&ids;
    activation=x;
    ggml_tensor pick=ids;
    slice_expert(routed,activation,pick,1,2);
    assert(routed.src[2]->data==choices+128 && routed.src[1]->data==input+2048);
    assert(routed.ne[2]==1 && activation.ne[2]==1 && pick.ne[1]==1);
    assert(ids.ne[1]==2 && x.ne[2]==2);
}
