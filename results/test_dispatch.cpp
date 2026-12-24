#include "dispatch.h"
#include <array>
#include <bit>
#include <cassert>
#include <cstdio>

int main() {
    std::array<uint32_t,8> ready{};
    for (unsigned mask=0;mask<256;mask++) {
        for (int j=0;j<8;j++) ready[j]=(mask>>j)&1;
        for (int minimum=1;minimum<=8;minimum++) {
            unsigned want=std::popcount(mask)>=minimum?mask:0;
            assert(micro_dispatch(ready.data(),8,minimum)==want);
        }
    }
    // A zero score covers both resident and unseen experts. Break ties by
    // expert ID. A prediction must never appear twice or have fewer than
    // three prompt observations.
    std::array<uint32_t,128> freq{};
    std::array<uint32_t,4> next{};
    freq[127]=12; freq[4]=7; freq[6]=7; freq[3]=2;
    assert(micro_prefetch(freq.data(),freq.size(),next.data(),4)==3);
    assert(next[0]==127 && next[1]==4 && next[2]==6);
    freq[0]=3; freq[1]=4; freq[2]=17;
    assert(micro_prefetch(freq.data(),freq.size(),next.data(),4)==4);
    assert(next[0]==2 && next[1]==127 && next[2]==4 && next[3]==6);
    // Only request-local slots are replaceable. The weakest such
    // slot must trail a cold expert by at least one decode observation.
    std::array<uint32_t,128> residency{};
    residency[0]=1; residency[4]=2; residency[6]=2; residency[2]=1;
    assert(micro_refresh(freq.data(),128,residency.data(),128)==0);
    freq[127]=13;
    assert(micro_refresh(freq.data(),128,residency.data(),128)==1+4*128+127);
    freq[4]=16;
    assert(micro_refresh(freq.data(),128,residency.data(),128)==1+6*128+127);
    residency[6]=1;
    assert(micro_refresh(freq.data(),128,residency.data(),128)==0);
    assert(micro_refresh(freq.data(),127,residency.data(),128)==0);
    // Vacancies can take an observed cold expert without a victim.
    assert(micro_admit(freq.data(),128,residency.data(),128,1)==1+128*128+127);
    assert(micro_admit(freq.data(),128,residency.data(),128,0)==0);
    freq.fill(0);
    freq[17]=5;
    assert(micro_admit(freq.data(),128,residency.data(),128,1)==0);
    freq[18]=freq[19]=6;
    assert(micro_admit(freq.data(),128,residency.data(),128,1)==1+128*128+18);
    assert(blood_last_trap_code()==0);
    puts("2048 dispatch choices and prompt predictions passed");
}
