#include "moe_merge.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(812);
    std::vector<float> x(128*8*2048+1),out(128*2048+1);
    std::array<float,128*8> weights;
    for (auto &v:x) v=(int(rng()%65536)-32768)/321.0f;
    for (auto &v:weights) v=(rng()%1024)/7531.0f;
    for (int n:{1,7,32,128}) {
        out.back()=999;
        merge_experts(x.data()+1,weights.data(),out.data()+1,n);
        for (int t=0;t<n;t++) for (int r=0;r<2048;r++) {
            float ref=0;
            for (int j=0;j<8;j++) {
                int k=8*t+j;
                volatile float part=x[1+k*2048+r]*weights[k];
                ref=j?ref+part:part;
            }
            if (memcmp(&ref,&out[1+t*2048+r],4)) {
                fprintf(stderr,"Routed sum mismatch at %d:%d\n",t,r);
                return 1;
            }
        }
    }
    puts("344064 exact router-ordered AVX2 sums");
}
