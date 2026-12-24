#include "moe_pages.h"
#include <array>
#include <cassert>
#include <cstdio>

int main() {
    std::array<size_t,3> offsets{137216,100663296,203415552};
    for (int n:{0,1,4,5,8,11,16,32}) {
        std::array<bool,128> cold{};
        for (int i=0;i<n;i++) cold[(43*i+17)%128]=true;
        auto layout=place_pages(offsets,cold);
        std::array<int,128> counts{};
        for (int i=0;i<128;i++) {
            int slot=layout.slot[i];
            assert(slot>=0 && slot<128);
            counts[slot]++;
            assert(layout.slot[slot]==i);
            for (int p=0;p<3;p++) {
                size_t bytes=p==2?2048*432:768*880;
                size_t start=offsets[p]+slot*bytes;
                for (auto page:layout.pages)
                    if (page+2097152>start && page<start+bytes) assert(cold[i]);
            }
        }
        for (int count:counts) assert(count==1);
        assert(layout.pages.size()*2097152<=size_t(n)*2236416);
        if (n>=8) assert(layout.pages.size()>=size_t(n)-2);
    }
    puts("7 page layouts cover only cold expert bytes");
}
