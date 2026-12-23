#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>

inline std::vector<int> ranked_ids(const std::vector<int> &counts) {
    std::vector<int> ids;
    for (int i=0;i<int(counts.size());i++) if (counts[i]) ids.push_back(i);
    std::sort(ids.begin(),ids.end(),[&](int a,int b) {
        return counts[a]!=counts[b]?counts[a]>counts[b]:a<b;
    });
    return ids;
}

inline void check_ids(const std::vector<int> &ids,int vocab) {
    for (int id:ids) if (id<0 || id>=vocab) throw std::runtime_error("Invalid draft vocabulary ID");
}
