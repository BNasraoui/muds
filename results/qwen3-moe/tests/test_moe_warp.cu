// Isolated Pascal expert projections. Compare bit patterns before timing.
#include "moe_gate.cu"
#include "moe_warp.cuh"
#include <random>
#include <vector>

template<class W,int n,int blocks>
void compare(std::mt19937 &rng) {
    constexpr bool gate=sizeof(W)==110;
    constexpr int choices=5;
    std::vector<W> matrix(8*n*blocks*(gate?2:1));
    for (auto &w:matrix) {
        auto bytes=reinterpret_cast<unsigned char *>(&w);
        for (unsigned j=0;j<sizeof(W);j++) bytes[j]=rng();
        w.d=__float2half((int(rng()%1024)-512)*1.e-6f);
        if constexpr (!gate) w.m=__float2half((int(rng()%1024)-512)*1.e-6f);
    }
    W *w;
    Q8 *q;
    int *ids;
    float *out;
    Q8 x[256];
    int order[8];
    check(cudaMalloc(&w,matrix.size()*sizeof(W)));
    check(cudaMalloc(&q,sizeof(x)));
    check(cudaMalloc(&ids,sizeof(order)));
    check(cudaMalloc(&out,8*n*4));
    check(cudaMemcpy(w,matrix.data(),matrix.size()*sizeof(W),cudaMemcpyHostToDevice));
    auto launch=[&](int k) {
        if constexpr (gate) {
            auto *g=w+8*n*blocks;
            if (!k) grouped_gate<4,4,true><<<dim3(n/4,8),128>>>(w,g,q,ids,out);
            if (k==1) striped_gate<4,4,false><<<dim3(n/4,8),128>>>(w,g,q,ids,out);
            if (k==2) striped_gate<4,4,true><<<dim3(n/4,8),128>>>(w,g,q,ids,out);
            if (k==3) striped_gate<8,2,false><<<dim3(n/8,8),256>>>(w,g,q,ids,out);
            if (k==4) striped_gate<8,2,true><<<dim3(n/8,8),256>>>(w,g,q,ids,out);
        } else {
            if (!k) micro_tail<16><<<dim3(n/8,8),128>>>(w,q,ids,out);
            if (k==1) staged_down<4><<<dim3(n/4,8),64>>>(w,q,ids,out);
            if (k==2) staged_down<8><<<dim3(n/8,8),128>>>(w,q,ids,out);
            if (k==3) staged_down<16><<<dim3(n/16,8),256>>>(w,q,ids,out);
            if (k==4) staged_down<32><<<dim3(n/32,8),512>>>(w,q,ids,out);
        }
        check(cudaGetLastError());
    };
    std::vector<float> expected(8*n),actual(8*n);
    for (int t=0;t<16;t++) {
        for (auto &a:x) {
            a.d=__float2half(t?(int(rng()%1024)-512)*1.e-5f:0);
            a.sum=__float2half(0);
            for (auto &v:a.q) v=rng();
        }
        for (int j=0;j<8;j++) order[j]=(3*j+t)%8;
        check(cudaMemcpy(ids,order,sizeof(order),cudaMemcpyHostToDevice));
        check(cudaMemcpy(q,x,sizeof(x),cudaMemcpyHostToDevice));
        for (int k=0;k<choices;k++) {
            check(cudaMemset(out,0xff,8*n*4));
            launch(k);
            check(cudaMemcpy(actual.data(),out,8*n*4,cudaMemcpyDeviceToHost));
            if (!k) expected=actual;
            else require(!memcmp(expected.data(),actual.data(),8*n*4),"expert warp mismatch");
        }
    }
    printf("%d exact %s outputs\n",16*8*n*(choices-1),gate?"gate":"down");
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int pass=0;pass<4;pass++) for (int j=0;j<choices;j++) {
        int k=pass%2?choices-1-j:j;
        check(cudaEventRecord(a));
        for (int i=0;i<500;i++) launch(k);
        check(cudaEventRecord(b));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms,a,b));
        printf("%s %d: %.3f us/launch\n",gate?"gate":"down",k,2*ms);
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaFree(w));
    check(cudaFree(q));
    check(cudaFree(ids));
    check(cudaFree(out));
}

int main() {
    std::mt19937 rng(39477);
    compare<Q3,768,8>(rng);
    compare<Q4,2048,3>(rng);
}
