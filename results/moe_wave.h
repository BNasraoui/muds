#pragma once
#include <algorithm>

// Each transfer group fits both existing pinned arenas (eight Q3
// matrices and three downs). The final group may be partially occupied.
struct PromptWave {
    int layer=0,first=0,count=0;
    const void *pairs[18]{},*downs[9]{};

    template<class Upload>
    void each(Upload upload) const {
        for (int i=0;i<count;i+=3) upload(i,first+i,std::min(3,count-i));
    }
};
