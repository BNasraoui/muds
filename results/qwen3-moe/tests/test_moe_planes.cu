// Screen hybrid Q3_K projection layouts before changing the split server.
#include "moe_split.cu"
#include "moe_planes.cuh"
#include <random>
#include <vector>

int main() {
    constexpr int slots=16;
    std::mt19937 rng(720);
    std::vector<Weight> src(slots*768*8);
    for (auto &w:src) {
        for (auto &v:w.high) v=rng();
        for (auto &v:w.low) v=rng();
        for (auto &v:w.scale) v=rng();
        w.d=__float2half((int(rng()%2048)-1024)*1.e-6f);
        w.pad=0;
    }
    auto bytes=src.size()*sizeof(Weight);
    Weight *original;
    Plane *planes;
    SplitBatch *device,host{};
    float *out;
    check(cudaMalloc(&original,bytes));
    check(cudaMalloc(&planes,bytes));
    check(cudaMalloc(&device,sizeof(host)));
    check(cudaMalloc(&out,1024*768*4));
    check(cudaMemcpy(original,src.data(),bytes,cudaMemcpyHostToDevice));
    transpose_planes<<<dim3(48,slots),128>>>(original,planes);
    check(cudaGetLastError());
    auto launch=[&](int jobs,int k) {
        dim3 grid(48,jobs);
        if (k==0) project<<<grid,128>>>(original,device,out);
        if (k==1) plane_project<1,false><<<grid,128>>>(planes,device,out);
        if (k==2) plane_project<2,false><<<grid,128>>>(planes,device,out);
        if (k==3) plane_project<4,false><<<grid,128>>>(planes,device,out);
        if (k==4) plane_project<2,true><<<grid,128>>>(planes,device,out);
        if (k==5) plane_project<4,true><<<grid,128>>>(planes,device,out);
        check(cudaGetLastError());
    };
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    int compared=0;
    for (int jobs:{2,6,10,16,128,384,1024}) {
        for (int j=0;j<jobs;j++) host.jobs[j]={(j*7+1)%slots,jobs<=16?0:j/8};
        for (auto &row:host.input) for (int i=0;i<8;i++) {
            float factor=(int(rng()%2048)-1024)*1.e-5f;
            memcpy(row+i*292,&factor,4);
            for (int k=0;k<256;k++) row[i*292+4+k]=rng();
        }
        check(cudaMemcpy(device,&host,sizeof(host),cudaMemcpyHostToDevice));
        std::vector<float> ref(jobs*768),got(ref.size());
        for (int k=0;k<6;k++) {
            check(cudaMemset(out,0xff,got.size()*4));
            launch(jobs,k);
            check(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
            if (!k) ref=got;
            else {
                if (memcmp(got.data(),ref.data(),got.size()*4)) {
                    fprintf(stderr,"Mismatch with %d jobs, variant %d\n",jobs,k);
                    return 1;
                }
                compared+=got.size();
            }
        }
        int repeat=jobs<=16?300:24;
        for (int pass=0;pass<4;pass++) for (int i=0;i<6;i++) {
            int k=pass%2?5-i:i;
            check(cudaEventRecord(a));
            for (int j=0;j<repeat;j++) launch(jobs,k);
            check(cudaEventRecord(b));
            check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms,a,b));
            printf("%d %d %.3f us/launch\n",jobs,k,1000*ms/repeat);
        }
    }
    printf("%d exact hybrid GPU outputs\n",compared);
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaFree(out));
    check(cudaFree(device));
    check(cudaFree(planes));
    check(cudaFree(original));
}
