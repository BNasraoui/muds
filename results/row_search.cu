// Offline only. Compare every pair of rows sharing a projection input.
#include <cublas_v2.h>
#include <cstdio>
#include <stdexcept>

namespace {
void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}
template<class T> struct Device {
    T *ptr = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&ptr,n*sizeof(T))); }
    ~Device() { cudaFree(ptr); }
};
struct Blas {
    cublasHandle_t handle;
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
};

__global__ void select_row(const float *gram,const float *inv,int n,int start,
                           int *index,float *cosine) {
    int i = start+blockIdx.x;
    const float *row = gram+size_t(blockIdx.x)*n;
    int best = -1;
    float value = 0;
    for (int j=threadIdx.x; j<n; j+=blockDim.x) {
        float s = row[j]*inv[j];
        if (i!=j && (best<0 || fabsf(s)>fabsf(value))) {
            value = s;
            best = j;
        }
    }
    __shared__ float score[256];
    __shared__ int id[256];
    int t = threadIdx.x;
    score[t] = value;
    id[t] = best;
    for (int d=128; d; d/=2) {
        __syncthreads();
        if (t<d && (id[t]<0 || fabsf(score[t+d])>fabsf(score[t]))) {
            score[t] = score[t+d];
            id[t] = id[t+d];
        }
    }
    if (!t) {
        index[i] = id[0];
        cosine[i] = score[0]*inv[i];
    }
}
}

extern "C" int search_rows(const float *w,const float *inv,int n,int cols,int tile,
                           int *index,float *cosine) try {
    Blas blas;
    Device<float> matrix(size_t(n)*cols),norm(n),gram(size_t(n)*tile),score(n);
    Device<int> id(n);
    check(cudaMemcpy(matrix.ptr,w,size_t(n)*cols*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(norm.ptr,inv,n*4,cudaMemcpyHostToDevice));
    float one = 1,zero = 0;
    for (int start=0; start<n; start+=tile) {
        int count = n-start<tile ? n-start : tile;
        check(cublasSgemm(blas.handle,CUBLAS_OP_T,CUBLAS_OP_N,n,count,cols,&one,
                          matrix.ptr,cols,matrix.ptr+size_t(start)*cols,cols,
                          &zero,gram.ptr,n));
        select_row<<<count,256>>>(gram.ptr,norm.ptr,n,start,id.ptr,score.ptr);
        check(cudaGetLastError());
    }
    check(cudaMemcpy(index,id.ptr,n*4,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(cosine,score.ptr,n*4,cudaMemcpyDeviceToHost));
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
