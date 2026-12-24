#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <vector>

constexpr size_t page_bytes=2*1024*1024;

struct ExpertLayout {
    std::array<int,128> slot;
    std::vector<size_t> pages;
};

// All three matrices of an expert must have the same slot. Pick a single
// contiguous cold interval that covers the most *whole* allocation pages.
inline ExpertLayout place_pages(std::array<size_t,3> offsets,const std::array<bool,128> &cold) {
    ExpertLayout best;
    int width=std::count(cold.begin(),cold.end(),true),start=0;
    for (int i=0;i+width<=128;i++) {
        std::vector<size_t> pages;
        for (int j=0;j<3;j++) {
            size_t stride=j==2?2048*432:768*880;
            size_t begin=offsets[j]+i*stride,end=begin+width*stride;
            for (size_t p=(begin+page_bytes-1)/page_bytes*page_bytes;p+page_bytes<=end;p+=page_bytes)
                pages.push_back(p);
        }
        if (pages.size()>best.pages.size()) {
            best.pages=std::move(pages);
            start=i;
        }
    }
    std::iota(best.slot.begin(),best.slot.end(),0);
    if (best.pages.empty()) return best;
    int target=start;
    for (int i=0;i<128;i++) if (cold[i] && (i<start || i>=start+width)) {
        while (cold[target]) target++;
        std::swap(best.slot[i],best.slot[target++]);
    }
    return best;
}
