#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// Inspect the public b8057 sequence snapshot *after* a scoring pass.
// One sequence, untransposed FP16 K and V, four heads of 128 each.
inline std::array<int,96> compare_kv(const std::vector<uint8_t> &ref,
                                     const std::vector<uint8_t> &actual,int tokens) {
    if (tokens<64 || tokens>2048 || ref.size()!=actual.size() ||
        ref.size()!=size_t(16+12*tokens+96*(12+tokens*1024)))
        throw std::runtime_error("Unexpected sequence snapshot size");
    size_t pos=0;
    auto expect=[&](uint32_t value) {
        if (std::memcmp(ref.data()+pos,&value,4) || std::memcmp(actual.data()+pos,&value,4))
            throw std::runtime_error("Unexpected sequence metadata");
        pos+=4;
    };
    expect(1);
    expect(tokens);
    for (int i=0;i<tokens;i++) { expect(i); expect(1); expect(0); }
    expect(0);
    expect(48);
    std::array<int,96> changed{};
    for (int &count:changed) {
        expect(1); // GGML_TYPE_F16
        expect(1024);
        expect(0);
        for (int i=0;i<tokens;i++,pos+=1024) {
            if (!std::memcmp(ref.data()+pos,actual.data()+pos,1024)) continue;
            if (i<tokens-64) throw std::runtime_error("KV prefix changed");
            count++;
        }
    }
    return changed;
}
