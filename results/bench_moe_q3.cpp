// Single-core prompt tile screen. The active weights fit in private L2.
#include "moe_q3.h"
#include <chrono>
#include <cstdio>
#include <random>

template<int N,bool offset>
[[gnu::noinline]] static void measure(const unsigned char *w,const unsigned char x[][8*292]) {
    alignas(32) float y[4][16];
    auto start=std::chrono::steady_clock::now();
    constexpr int repeats=4096;
    for (int k=0;k<repeats;k++) {
        for (int j=0;j<16;j++) {
            q3_row<N,offset>(w+j*880,x[0],y[0]+j,x[1],y[1]+j,x[2],y[2]+j,x[3],y[3]+j);
        }
        asm volatile(""::"m"(y):"memory");
    }
    auto delta=std::chrono::steady_clock::now()-start;
    printf("%d %d %.2f ns/output\n",N,int(offset),std::chrono::duration<double,std::nano>(delta).count()/(16*N*repeats));
}

int main() {
    std::mt19937 rng(3768);
    alignas(32) unsigned char w[16*880],x[4][8*292],offset[4][8*292];
    for (auto &v:w) v=rng();
    for (int j=0;j<16*880;j+=110) {
        auto d=_cvtss_sh(0.001f,0);
        memcpy(w+j+108,&d,2);
    }
    for (int i=0;i<4;i++) {
        for (auto &v:x[i]) v=rng();
        float d=.02f;
        for (int j=0;j<8;j++) memcpy(x[i]+292*j,&d,4);
        q3_offset(x[i],offset[i]);
    }
    for (int pass=0;pass<4;pass++) {
        for (int i=0;i<2;i++) {
            if ((pass+i)%2) {
                measure<1,true>(w,offset);
                measure<2,true>(w,offset);
                measure<4,true>(w,offset);
            } else {
                measure<1,false>(w,x);
                measure<2,false>(w,x);
                measure<4,false>(w,x);
            }
        }
    }
}
