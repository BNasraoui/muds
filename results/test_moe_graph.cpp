#include "moe_graph.h"
#include <cassert>

int main() {
    ggml_tensor a{},b{};
    a.op=GGML_OP_MUL_MAT;
    a.data=&a;
    a.src[0]=&b;
    b.ne[0]=2048;
    b.data=&b;
    GraphNode saved(a);
    assert(saved.matches(a));
    b.data=&a;
    assert(!saved.matches(a));
    b.data=&b;
    b.ne[0]=4096;
    assert(!saved.matches(a));
    b.ne[0]=2048;
    a.op_params[3]=1;
    assert(!saved.matches(a));
    a.op_params[3]=0;
    a.nb[2]=4;
    assert(!saved.matches(a));
    a.nb[2]=0;
    a.src[1]=&b;
    assert(!saved.matches(a));
    a.src[1]=nullptr;
    assert(saved.matches(a));
}
