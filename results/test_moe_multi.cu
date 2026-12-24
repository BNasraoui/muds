// Compare every FP32 lane with four ordinary single-position launches.
#include "moe_gate.cu"
#include <random>
#include <vector>

template<class W,int blocks,int n>
void compare(std::mt19937 &rng) {
    std::vector<W> weights(n*blocks);
    for (auto &w:weights) {
        auto *p=reinterpret_cast<unsigned char *>(&w);
        for (size_t i=0;i<sizeof(w);i++) p[i]=rng();
        w.d=__float2half((int(rng()%1024)-512)*1.e-6f);
        if constexpr (sizeof(W)==144) w.m=__float2half((int(rng()%1024)-512)*1.e-6f);
    }
    W *matrix;
    Q8 *x;
    float *out;
    constexpr int width=8,stride=8*blocks;
    check(cudaMalloc(&matrix,weights.size()*sizeof(W)));
    check(cudaMalloc(&x,width*stride*sizeof(Q8)));
    check(cudaMalloc(&out,width*n*4));
    check(cudaMemcpy(matrix,weights.data(),weights.size()*sizeof(W),cudaMemcpyHostToDevice));
    std::vector<float> ref(width*n),actual(width*n);
    Q8 inputs[width*stride]{};
    for (int j=0;j<width*stride;j++) {
        auto &a=inputs[j];
        a.d=__float2half(j<stride?0.f:(int(rng()%1024)-512)*1.e-5f);
        for (int &v:a.q) v=rng();
    }
    check(cudaMemcpy(x,inputs,sizeof(inputs),cudaMemcpyHostToDevice));
    for (int t=0;t<width;t++) {
        if constexpr (sizeof(W)==110)
            grouped_gate<8,2,true,false><<<n/8,256>>>(matrix,nullptr,x+stride*t,nullptr,out+n*t);
        else
            staged_dense<blocks,4,4><<<n/4,128>>>(matrix,x+stride*t,nullptr,out+n*t);
    }
    check(cudaMemcpy(ref.data(),out,width*n*4,cudaMemcpyDeviceToHost));
    check(cudaMemset(out,0xff,width*n*4));
    multi_dense<blocks><<<dim3(n/8,width/4),256>>>(matrix,x,out);
    check(cudaGetLastError());
    check(cudaMemcpy(actual.data(),out,width*n*4,cudaMemcpyDeviceToHost));
    require(!memcmp(ref.data(),actual.data(),width*n*4),"four-position dense mismatch");
    printf("%d exact outputs, block bytes %zu\n",width*n,sizeof(W));
    check(cudaFree(out));
    check(cudaFree(x));
    check(cudaFree(matrix));
}

int main() {
    std::mt19937 rng(736);
    compare<Q3,8,4096>(rng);
    compare<Q3,8,512>(rng);
    compare<Q4,8,512>(rng);
    compare<Q4,16,2048>(rng);
    compare<Q6,8,151936>(rng);
}
