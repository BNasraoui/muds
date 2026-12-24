#include "moe_width_kv.h"
#include <cassert>

int main() {
    std::vector<uint8_t> data;
    auto push=[&](uint32_t value) {
        for (int i=0;i<4;i++) data.push_back(value>>(8*i));
    };
    push(1);
    push(66);
    for (int i=0;i<66;i++) { push(i); push(1); push(0); }
    push(0);
    push(48);
    for (int i=0;i<96;i++) {
        push(1); push(1024); push(0);
        data.resize(data.size()+66*1024);
    }
    auto changed=data;
    changed.back()=1;
    changed[changed.size()-1025]=1;
    changed[changed.size()-1026]=2;
    auto result=compare_kv(data,changed,66);
    assert(result[95]==2);
    for (int i=0;i<95;i++) assert(!result[i]);
    auto bad=[&]() {
        try { compare_kv(data,changed,66); }
        catch (const std::runtime_error &) { return true; }
        return false;
    };
    changed[changed.size()-66*1024]=1;
    assert(bad()); // different prefix
    changed=data;
    changed[8]=1;
    assert(bad()); // mismatched position
    changed=data;
    changed.pop_back();
    assert(bad());
}
