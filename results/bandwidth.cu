// Independent read-bandwidth reference; compile with nvcc -O3 -arch=sm_61.
// Each thread consumes multiple uint4s and writes a checksum to prevent
// elimination of the loads. The reported number counts only input bytes.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

template<int Reads>
__global__ void stream_read(const uint4 *__restrict__ src, unsigned *dst) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned sum = 0;
    #pragma unroll
    for (int j = 0; j < Reads; ++j) {
        uint4 v = src[i + j*blockDim.x*gridDim.x];
        sum ^= (v.x ^ v.y) ^ (v.z ^ v.w);
    }
    dst[i] = sum;
}

template<int Reads>
void rate(uint4 *src, unsigned *dst, size_t bytes) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    float times[11];
    for (int i = -1; i < 11; ++i) {
        check(cudaEventRecord(start));
        stream_read<Reads><<<bytes/(sizeof(uint4)*Reads*256),256>>>(src, dst);
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        if (i >= 0) check(cudaEventElapsedTime(times+i, start, stop));
    }
    std::sort(times, times+11);
    std::printf("%d reads: %.2f GB/s\n", Reads, bytes/1e6/times[5]);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}

int main() {
    constexpr size_t bytes = 1ull << 30;
    uint4 *src;
    unsigned *dst;
    check(cudaMalloc(&src, bytes));
    check(cudaMalloc(&dst, bytes/32));
    check(cudaMemset(src, 42, bytes));
    rate<8>(src, dst, bytes);
    rate<16>(src, dst, bytes);
    rate<32>(src, dst, bytes);
    check(cudaFree(dst));
    check(cudaFree(src));
}
