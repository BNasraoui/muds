#pragma once
#include <algorithm>
#include <span>

// Look only at generated IDs, never the prompt. Require six consecutive
// copies and at least 64 tokens of exact repetition before stopping.
inline bool repeating_suffix(std::span<const int> ids) {
    if (ids.size() < 64) return false;
    for (size_t period = 1; period <= 64 && period * 6 <= ids.size(); ++period) {
        auto tail = ids.last(std::max<size_t>(64, period * 6));
        if (std::equal(tail.begin() + period, tail.end(), tail.begin())) return true;
    }
    return false;
}
