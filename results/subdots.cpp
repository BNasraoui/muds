// The input is transposed: each column below contains integer operands
// for one fixed activation position. Never mix positions or tokens.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

struct Entry {
    uint64_t key;
    int count,last;
};

template<class T> static T canonical(T v) {
    // Center lane zero. Differences of the signed Q4/5/6 codes are in
    // [-63,63], so byte subtraction modulo 256 is unambiguous.
    T pos = 0,neg = 0;
    for (unsigned j=1; j<sizeof(T); ++j) {
        int d = int(uint8_t(v>>(8*j)))-int(uint8_t(v));
        pos |= T(uint8_t(d))<<(8*j);
        neg |= T(uint8_t(-d))<<(8*j);
    }
    return std::min(pos,neg);
}

template<class T,bool Affine>
static void survey(const T *data,int rows,int columns,int64_t *result) {
    unsigned capacity = 1;
    while (capacity<unsigned(rows)*2) capacity *= 2;
    #pragma omp parallel
    {
        std::vector<Entry> table(capacity);
        std::vector<int> hist(rows+1);
        int64_t local[14]{};
        #pragma omp for schedule(static)
        for (int col=0; col<columns; ++col) {
            std::fill(table.begin(),table.end(),Entry{});
            std::fill(hist.begin(),hist.end(),0);
            int high = 0,distinct = 0;
            const T *v = data+size_t(col)*rows;
            for (int r=0; r<rows; ++r) {
                T raw = v[r],key = Affine ? canonical(raw) : raw;
                local[0] += !raw;
                local[1] += raw==T(~T(0)/255)*T(uint8_t(raw));
                uint64_t h = (uint64_t(key)^(uint64_t(key)>>31))*0x9e3779b97f4a7c15ull;
                unsigned p = unsigned(h>>32)&(capacity-1);
                while (table[p].count && table[p].key!=key) p=(p+1)&(capacity-1);
                Entry &a = table[p];
                if (a.count) {
                    int diff = r^a.last;
                    local[2] += diff<2;
                    local[3] += diff<8;
                    local[4] += diff<32;
                    local[5] += diff<128;
                    local[6] += diff<1024;
                    --hist[a.count];
                } else {
                    a.key = key;
                    ++distinct;
                }
                a.last = r;
                ++hist[++a.count];
                high = std::max(high,a.count);
            }
            local[7] += rows-distinct;
            local[8] += high;
            int seen = 0;
            for (int n=high; n && seen<256; --n) {
                for (int i=0; i<3; ++i) {
                    const int k[] = {8,32,256};
                    local[9+i] += n*std::clamp(k[i]-seen,0,hist[n]);
                }
                seen += hist[n];
            }
            local[12] += distinct<=256;
            local[13] += distinct<=65536;
        }
        #pragma omp critical
        for (int i=0; i<14; ++i) result[i] += local[i];
    }
}

extern "C" void subdots(const void *data,int rows,int columns,int width,int affine,int64_t *result) {
    if (width==4) {
        auto *v = static_cast<const uint32_t *>(data);
        if (affine) survey<uint32_t,true>(v,rows,columns,result);
        else survey<uint32_t,false>(v,rows,columns,result);
    } else {
        auto *v = static_cast<const uint64_t *>(data);
        if (affine) survey<uint64_t,true>(v,rows,columns,result);
        else survey<uint64_t,false>(v,rows,columns,result);
    }
}

// Minimize dictionary size by swapping coordinates between two fragments
// at a time. Candidate keys are exact, even when their hashes collide.
template<class T,bool Affine>
static void arrange(const uint8_t *data,int rows,int cols,int span,int trials,bool pad,int *out) {
    constexpr int w = sizeof(T);
    unsigned size = 1;
    while (size<unsigned(rows)*2) size *= 2;
    #pragma omp parallel
    {
        std::vector<T> table(size),keys(rows);
        std::vector<std::pair<int,int>> pairs;
        for (int i=0; i<span; ++i)
            for (int j=i+1; j<span; ++j)
                if (i/w!=j/w) pairs.emplace_back(i,j);
        #pragma omp for schedule(static)
        for (int b=0; b<cols; b+=span) {
            std::mt19937 rng(1070+b);
            auto swaps = pairs;
            auto score = [&](const int *p) {
                std::fill(table.begin(),table.end(),T(0));
                for (int r=0; r<rows; ++r) {
                    T v = 0;
                    for (int j=0; j<w; ++j) v |= T(data[size_t(p[j])*rows+r])<<(j*8);
                    keys[r] = Affine ? canonical(v) : v;
                }
                int distinct = 0;
                bool zero = false;
                for (T v : keys) {
                    if (!v) { zero = true; continue; }
                    uint64_t h = (uint64_t(v)^(uint64_t(v)>>31))*0x9e3779b97f4a7c15ull;
                    unsigned ix = unsigned(h>>32)&(size-1);
                    while (table[ix] && table[ix]!=v) ix = (ix+1)&(size-1);
                    distinct += !table[ix];
                    table[ix] = v;
                }
                return distinct+int(zero);
            };
            int *p = out+b, cost[8]{};
            std::iota(p,p+span,b);
            for (int i=0; i<span/w; ++i) cost[i] = score(p+i*w);
            auto rounded = [](int n) { return (n+31)/32; };
            // An alternative starting point can escape flat regions where
            // no single swap produces a repeated fragment.
            int seed[32],alt[8];
            int64_t frequency[32]{};
            for (int j=0; j<span; ++j) {
                seed[j] = b+j;
                int hist[256]{};
                for (int r=0; r<rows; ++r)
                    frequency[j] += hist[data[size_t(b+j)*rows+r]]++;
            }
            std::sort(seed,seed+span,[&](int a,int c) {
                if (frequency[a-b]!=frequency[c-b]) return frequency[a-b]>frequency[c-b];
                auto x = data+size_t(a)*rows,y = data+size_t(c)*rows;
                return std::lexicographical_compare(x,x+rows,y,y+rows);
            });
            int diff = 0,extra = 0;
            for (int i=0; i<span/w; ++i) {
                alt[i] = score(seed+i*w);
                diff += alt[i]-cost[i];
                extra += rounded(alt[i])-rounded(cost[i]);
            }
            if (pad ? (extra<0 || (!extra && diff<0)) : diff<0) {
                std::copy_n(seed,span,p);
                std::copy_n(alt,span/w,cost);
            }
            for (int t=0; t<trials; ++t) {
                int k = t%swaps.size();
                if (!k) std::shuffle(swaps.begin(),swaps.end(),rng);
                auto [i,j] = swaps[k];
                int a = i/w,c = j/w;
                std::swap(p[i],p[j]);
                int x = score(p+a*w),y = score(p+c*w);
                int delta = x+y-cost[a]-cost[c];
                int warps = rounded(x)+rounded(y)-rounded(cost[a])-rounded(cost[c]);
                if (pad ? (warps<0 || (!warps && delta<0)) : delta<0) {
                    cost[a] = x;
                    cost[c] = y;
                } else std::swap(p[i],p[j]);
            }
        }
    }
}

extern "C" void dot_order(const uint8_t *data,int rows,int cols,int span,int width,int trials,
                          int affine,int pad,int *out) {
    if (width==8) arrange<uint64_t,false>(data,rows,cols,span,trials,pad,out);
    else if (affine) arrange<uint32_t,true>(data,rows,cols,span,trials,pad,out);
    else arrange<uint32_t,false>(data,rows,cols,span,trials,pad,out);
}

// Exhaust every four-coordinate set in sampled Q4/Q5 groups. A balanced
// odd radix represents signed differences uniquely. Negating all three
// differences negates that integer, so absolute value folds only the sign.
template<int B>
static void all_fours(const uint8_t *data,int rows,const int *groups,int n,int *costs) {
    constexpr int radix = 2*B-1;
    #pragma omp parallel
    {
        std::vector<uint64_t> raw(B*B*B*B/64),folded(radix*radix*radix/128+1);
        #pragma omp for
        for (int i=0; i<n; ++i) {
            std::fill(raw.begin(),raw.end(),0);
            std::fill(folded.begin(),folded.end(),0);
            const int *g = groups+4*i;
            auto a = data+rows*g[0],b = data+rows*g[1],c = data+rows*g[2],d = data+rows*g[3];
            for (int r=0; r<rows; ++r) {
                int x = a[r]+B*(b[r]+B*(c[r]+B*d[r]));
                int y = std::abs((b[r]-a[r])+radix*((c[r]-a[r])+radix*(d[r]-a[r])));
                raw[x>>6] |= uint64_t(1)<<(x&63);
                folded[y>>6] |= uint64_t(1)<<(y&63);
            }
            int u = 0,v = 0;
            for (auto x : raw) u += __builtin_popcountll(x);
            for (auto y : folded) v += __builtin_popcountll(y);
            costs[2*i] = u;
            costs[2*i+1] = v;
        }
    }
}

extern "C" void four_costs(const uint8_t *data,int rows,int bits,const int *groups,int n,int *costs) {
    if (bits==4) all_fours<16>(data,rows,groups,n,costs);
    else all_fours<32>(data,rows,groups,n,costs);
}
