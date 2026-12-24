// Can the host reproduce the exact GPU down dot for a nonresident expert?
#include "moe_gate.cu"
#include <random>
#include <vector>

extern void cold_rows(const void *weights,const void *input,float *output,int n);
extern void cold_bench(const void *weights,const void *input,float *output);

int main() {
    std::mt19937 rng(8752);
    constexpr int n=8*2048;
    std::vector<Q4> weights(n*3);
    Q8 inputs[8*32];
    int ids[8];
    Q4 *w;
    Q8 *x;
    float *dst;
    int *index;
    check(cudaMalloc(&w,n*432));
    check(cudaMalloc(&x,sizeof(inputs)));
    check(cudaMalloc(&dst,n*4));
    check(cudaMalloc(&index,sizeof(ids)));
    std::vector<float> ref(n),actual(n);
    for (int trial=0;trial<12;trial++) {
        for (auto &b:weights) {
            b.d=__float2half((int(rng()%2048)-1024)*1.e-5f);
            b.m=__float2half((int(rng()%2048)-1024)*1.e-5f);
            for (auto &s:b.scales) s=rng();
            for (auto &v:b.bits) v=rng();
        }
        for (auto &b:inputs) {
            b.d=__float2half(trial?(int(rng()%2048)-1024)*1.e-5f:0);
            b.sum=__float2half(0);
            for (auto &v:b.q) v=trial==1?int(0x80808080):int(rng());
        }
        for (int k=0;k<8;k++) ids[k]=(3*k+trial)%8;
        check(cudaMemcpy(w,weights.data(),n*432,cudaMemcpyHostToDevice));
        check(cudaMemcpy(x,inputs,sizeof(inputs),cudaMemcpyHostToDevice));
        check(cudaMemcpy(index,ids,sizeof(ids),cudaMemcpyHostToDevice));
        micro_tail<16><<<dim3(256,8),128>>>(w,x,index,dst);
        check(cudaGetLastError());
        check(cudaMemcpy(ref.data(),dst,n*4,cudaMemcpyDeviceToHost));
        for (int k=0;k<8;k++)
            cold_rows(weights.data()+ids[k]*6144,inputs+32*k,actual.data()+2048*k,2048);
        for (int j=0;j<n;j++) if (memcmp(&ref[j],&actual[j],4)) {
            fprintf(stderr,"trial %d row %d: expected %a got %a\n",trial,j,ref[j],actual[j]);
            return 1;
        }
    }
    printf("%d exact Q4_K x Q8_1 outputs\n",12*n);
    cold_bench(weights.data(),inputs,actual.data());
    check(cudaFree(w));
    check(cudaFree(x));
    check(cudaFree(dst));
    check(cudaFree(index));
}
