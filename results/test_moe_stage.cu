// Isolated, unbatched CUDA Q4_K and Q6_K dense projection comparison.
#include "moe_gate.cu"
#include <random>
#include <vector>

template<class W,int blocks,int n>
void screen(std::mt19937 &rng) {
    constexpr int bits=sizeof(W)==210?6:4;
    std::vector<W> host(n*blocks);
    for (auto &w:host) {
        auto bytes=reinterpret_cast<unsigned char *>(&w);
        for (unsigned j=0;j<sizeof(W);j++) bytes[j]=rng();
        w.d=__float2half((int(rng()%1024)-512)*1.e-6f);
        if constexpr (bits==4) w.m=__float2half((int(rng()%1024)-512)*1.e-6f);
    }
    W *dev;
    Q8 *q;
    float *out,*bias;
    check(cudaMalloc(&dev,host.size()*sizeof(W)));
    check(cudaMalloc(&q,8*blocks*sizeof(Q8)));
    check(cudaMalloc(&out,n*4));
    check(cudaMalloc(&bias,n*4));
    check(cudaMemcpy(dev,host.data(),host.size()*sizeof(W),cudaMemcpyHostToDevice));
    auto run=[&](int mode,bool add) {
        auto b=add?bias:nullptr;
        if (mode==0) micro_dense<bits,blocks><<<n/4,128>>>(dev,q,b,out);
        if (mode==1) staged_dense<blocks,4,4><<<n/4,128>>>(dev,q,b,out);
        if (mode==2) staged_dense<blocks,8,2><<<n/8,256>>>(dev,q,b,out);
        if (mode==3) staged_dense<blocks,8,4><<<n/8,256>>>(dev,q,b,out);
        if (mode==4) staged_dense<blocks,16,2><<<n/16,512>>>(dev,q,b,out);
        check(cudaGetLastError());
    };
    std::vector<float> ref(n),actual(n);
    for (int t=0;t<8;t++) {
        Q8 input[8*blocks];
        for (auto &x:input) {
            x.d=__float2half(t?(int(rng()%1024)-512)*1.e-5f:0);
            x.sum=__float2half(0);
            for (auto &v:x.q) v=rng();
        }
        for (auto &v:actual) v=(int(rng()%1024)-512)*1.e-4f;
        check(cudaMemcpy(bias,actual.data(),n*4,cudaMemcpyHostToDevice));
        check(cudaMemcpy(q,input,sizeof(input),cudaMemcpyHostToDevice));
        for (int mode=0;mode<=4;mode++) {
            check(cudaMemset(out,0xff,n*4));
            run(mode,t%2 && n==2048);
            check(cudaMemcpy(actual.data(),out,n*4,cudaMemcpyDeviceToHost));
            if (!mode) ref=actual;
            else require(!memcmp(ref.data(),actual.data(),n*4),"staged dense mismatch");
        }
    }
    printf("%d exact Q%d outputs, %d rows\n",n*32,bits,n);
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    constexpr int repeat=bits==6?40:800;
    for (int pass=0;pass<4;pass++) for (int j=0;j<5;j++) {
        int k=pass%2?4-j:j;
        check(cudaEventRecord(a));
        for (int i=0;i<repeat;i++) run(k,n==2048);
        check(cudaEventRecord(b));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms,a,b));
        printf("rows %d variant %d: %.3f us/launch\n",n,k,1000*ms/repeat);
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaFree(dev));
    check(cudaFree(q));
    check(cudaFree(out));
    check(cudaFree(bias));
}

int main() {
    std::mt19937 rng(3912);
    screen<Q4,16,2048>(rng);
    screen<Q4,8,512>(rng);
    screen<Q6,8,151936>(rng);
}
