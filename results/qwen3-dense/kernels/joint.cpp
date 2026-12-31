// Minimize the fit-set reads of two independently skippable 8-code groups
// per 32-input scale. All 4096 output rows must use the same coordinates.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

extern "C" void joint_order(const uint8_t *q,int rows,int blocks,const uint64_t *events,
                            int words,const int *seeds,int n,int *out) {
    #pragma omp parallel
    {
        // 20 bits identify four actual Q5 codes, including their signs.
        std::vector<uint32_t> seen(1<<20);
        uint32_t epoch = 0;
        auto count = [&](const int *p) {
            ++epoch;
            auto a=q+p[0]*rows,b=q+p[1]*rows,c=q+p[2]*rows,d=q+p[3]*rows;
            int total = 0;
            for (int r=0;r<rows;++r) {
                int key = a[r]+32*(b[r]+32*(c[r]+32*d[r]));
                total += seen[key]!=epoch;
                seen[key] = epoch;
            }
            return total;
        };
        auto live = [&](const int *p) {
            int total = 0;
            for (int i=0;i<words;++i) {
                uint64_t mask = 0;
                for (int j=0;j<8;++j) mask |= events[p[j]*words+i];
                total += __builtin_popcountll(mask);
            }
            return total;
        };
        struct Cost {
            int entries[4],active[2];
            int size() const { return entries[0]+entries[1]+entries[2]+entries[3]; }
            int64_t bytes(int rows) const {
                int64_t v = 0;
                for (int i=0;i<2;++i)
                    v += int64_t(active[i])*(6*rows+5*(entries[2*i]+entries[2*i+1]));
                return v; // in half-bytes; the always-live half costs the same
            }
        };
        auto better = [&](const Cost &a,const Cost &b) {
            if (a.size()>8096) return false;
            return b.size()>8096 || a.bytes(rows)<b.bytes(rows) ||
                   (a.bytes(rows)==b.bytes(rows) && a.size()<b.size());
        };
        #pragma omp for
        for (int b=0;b<blocks;++b) {
            int *p = out+32*b;
            Cost best{};
            for (int i=0;i<n;++i) {
                const int *s = seeds+(i*blocks+b)*32;
                Cost cost{};
                for (int j=0;j<4;++j) cost.entries[j] = count(s+4*j);
                for (int j=0;j<2;++j) cost.active[j] = live(s+8*j);
                if (!i || better(cost,best)) {
                    std::copy_n(s,32,p);
                    best = cost;
                }
            }
            std::vector<std::pair<int,int>> swaps;
            for (int i=0;i<16;++i)
                for (int j=i+1;j<32;++j)
                    if (i/4!=j/4) swaps.emplace_back(i,j);
            std::mt19937 rng(1804+b);
            for (int pass=0;pass<2;++pass) {
                std::shuffle(swaps.begin(),swaps.end(),rng);
                for (auto [i,j] : swaps) {
                    std::swap(p[i],p[j]);
                    Cost cost = best;
                    cost.entries[i/4] = count(p+i/4*4);
                    if (j<16) cost.entries[j/4] = count(p+j/4*4);
                    if (i/8!=j/8) {
                        cost.active[i/8] = live(p+i/8*8);
                        if (j<16) cost.active[j/8] = live(p+j/8*8);
                    }
                    if (better(cost,best)) best = cost;
                    else std::swap(p[i],p[j]);
                }
            }
        }
    }
}
