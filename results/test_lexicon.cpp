#include <cassert>
#include <vector>
#include "lexicon.hpp"

int main() {
    std::vector<int> counts{0,100,7,3,1,7,8,0};
    auto ids=ranked_ids(counts);
    assert((ids==std::vector<int>{1,6,2,5,3,4}));
    // Invalid entries must not become GPU gather indices.
    check_ids(ids,8);
    for (int bad:{-1,8,1000}) {
        ids.back()=bad;
        bool caught=false;
        try {check_ids(ids,8);} catch (const std::runtime_error &) {caught=true;}
        assert(caught);
    }
}
