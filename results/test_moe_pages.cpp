#include "moe_pages.h"
#include "moe_wave.h"
#define MICRO_PAGES
#include "moe_gate.h"
#include <array>
#include <cassert>
#include <cstdio>

int main() {
    for (int n=0;n<=9;n++) {
        PromptWave wave;
        wave.count=n;
        wave.layer=23;
        wave.first=12;
        int offset=0;
        wave.each([&](int pos,int slot,int count) {
            assert(pos==offset && slot==12+pos && count>=1 && count<=3);
            offset+=count;
        });
        assert(offset==n);
    }
    assert(joined_slots(0)==13);
    assert(joined_slots(260ull<<20)==17);
    assert(joined_slots(640ull<<20)==24);
    assert(joined_slots(740ull<<20)==26);
    for (int slots:{17,24,26}) for (int l=0;l<26;l++) {
        for (int j=0;j<slots;j++) {
            int base=2*(slots*l+j);
            assert(joined_down(base,slots,l)==j);
            assert(joined_down(base,slots,l+1)==-1);
            assert(joined_down(base+1,slots,l)==-1);
        }
    }
    PageRoutes routes;
    for (int n:{31,32,128,129,135,136,256,257,2047}) {
        routes.prompt(n);
        for (int left=n;left>0;left-=128) {
            for (int l=0;l<47;l++) {
                assert(routes.take(0)==-1);
                assert(routes.take(std::min(left,128))==l);
            }
            if (left<=128) {
                assert(!routes.finish_prompt());
                assert(routes.take(1)==47);
            }
        }
        assert(routes.finish_prompt());
        for (int i=0;i<96;i++) assert(routes.take(1)==i%48);
        assert(!routes.finish_decode(1));
        assert(routes.finish_decode(2));
    }
    puts("9 prompt lengths preserve page routes across microbatches");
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
    puts("8 page layouts cover only cold expert bytes");
}
