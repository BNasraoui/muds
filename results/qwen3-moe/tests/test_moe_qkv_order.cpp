#include "moe_qkv.h"
#include <cassert>
#include <cstdio>

int main() {
    int src[2],scratch[2],stream[2];
    QkvOrder q;
    assert(q.complete());
    for (int i=0;i<96;i++) {
        // Consecutive layers can recycle the same addresses.
        assert(q.quant(src,scratch,stream)==QkvOrder::first);
        assert(!q.complete());
        assert(!q.project(512,scratch,stream));
        assert(!q.project(4096,scratch+1,stream));
        assert(q.project(4096,scratch,stream));
        for (int j=0;j<2;j++) {
            assert(q.quant(src+1,scratch,stream)==QkvOrder::invalid);
            assert(q.quant(src,scratch,stream+1)==QkvOrder::invalid);
            assert(q.quant(src,scratch+j,stream)==QkvOrder::reuse);
            assert(!q.complete());
            assert(!q.project(512,scratch+j,stream+1));
            assert(q.project(512,scratch+j,stream));
        }
        assert(q.complete());
    }
    assert(!q.project(4096,scratch,stream));
    puts("96 ordered Q/V/K groups, including same-address layer boundaries");
}
