// Offline GGUF integer operands. Compare values *before* applying the row's
// own floating-point scales, where integer dot reuse is exact.
#include <algorithm>
#include <cstdint>
#include <cstring>

extern "C" void decode_codes(const uint8_t *src, int bits, int n, int8_t *dst) {
    #pragma omp parallel for
    for (int i=0; i<n/32; ++i) {
        int g = i%8;
        int8_t *q = dst+i*32;
        if (bits==4) {
            auto *p = src+(i/8)*144+16+(g/2)*32;
            for (int j=0; j<32; ++j) q[j] = (p[j]>>(4*(g%2)))&15;
        } else if (bits==5) {
            auto *p = src+i*22;
            unsigned high;
            std::memcpy(&high,p+2,4);
            for (int j=0; j<32; ++j)
                q[j] = ((p[6+j%16]>>(4*(j/16)))&15)+int((high>>j)&1)*16-16;
        } else {
            auto *p = src+(i/8)*210;
            auto *lo = p+(g/4)*64+(g%2)*32;
            auto *hi = p+128+(g/4)*32;
            for (int j=0; j<32; ++j)
                q[j] = ((lo[j]>>(4*((g/2)%2)))&15)+((hi[j]>>(2*(g%4)))&3)*16-32;
        }
    }
}

// For sign s, a whole DP4A term vanishes iff all four differences
// t-s*r equal the chosen block offset c. Pick the most common eligible
// c for each sign and charge neither sign nor offset to this estimate.
template<int N>
static int matches(const int8_t *t,const int8_t *r) {
    int best = 0;
    for (int s : {1,-1}) {
        int offsets[N/4],n = 0;
        for (int j=0; j<N; j+=4) {
            int c = t[j]-s*r[j];
            if (t[j+1]-s*r[j+1]!=c || t[j+2]-s*r[j+2]!=c || t[j+3]-s*r[j+3]!=c)
                continue;
            int score = 1;
            for (int k=0; k<n; ++k) score += offsets[k]==c;
            offsets[n++] = c;
            best = std::max(best,score);
        }
    }
    return best;
}

struct Result {
    int same_scalar,same_word,affine_words,affine_groups,raw_words,independent_half_words;
};
extern "C" void row_stats(const float *w,const int8_t *q,const int *idx,const float *cos,
                          int n,int cols,Result *out) {
    #pragma omp parallel for
    for (int i=0; i<n; ++i) {
        int a = i*cols,b = idx[i]*cols;
        float s = cos[i]<0 ? -1.f : 1.f;
        Result stats{};
        for (int j=0; j<cols; j+=32) {
            auto *t = q+a+j, *r = q+b+j;
            int count = matches<32>(t,r);
            stats.affine_words += count;
            stats.affine_groups += count==8;
            stats.independent_half_words += matches<16>(t,r)+matches<16>(t+16,r+16);
            for (int h=0; h<32; h+=4) {
                int same = 0;
                for (int k=0; k<4; ++k) same += w[a+j+h+k]==s*w[b+j+h+k];
                stats.same_scalar += same;
                stats.same_word += same==4;
                stats.raw_words += !std::memcmp(t+h,r+h,4);
            }
        }
        out[i] = stats;
    }
}
