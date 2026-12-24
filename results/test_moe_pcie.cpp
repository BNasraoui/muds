// Host-to-device and device-to-host separately. No PCI config writes.
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(rc));
        std::exit(1);
    }
}

static std::string read(const std::filesystem::path &path) {
    std::ifstream in(path);
    std::string value;
    if (!std::getline(in,value)) throw std::runtime_error(path.string());
    return value;
}

static void link_status(const std::filesystem::path &path) {
    std::printf("%s: %s x%s (max %s x%s)\n",path.filename().c_str(),
                read(path/"current_link_speed").c_str(),read(path/"current_link_width").c_str(),
                read(path/"max_link_speed").c_str(),read(path/"max_link_width").c_str());
}

int main() {
    constexpr int capacity=16<<20;
    char bus[32];
    check(cudaDeviceGetPCIBusId(bus,sizeof bus,0));
    for (char &c:bus) {
        if (!c) break;
        if (c>='A' && c<='F') c+='a'-'A';
    }
    auto gpu=std::filesystem::canonical(std::filesystem::path("/sys/bus/pci/devices")/bus);
    unsigned char *host,*device;
    check(cudaMallocHost(reinterpret_cast<void **>(&host),capacity));
    check(cudaMalloc(reinterpret_cast<void **>(&device),capacity));
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    for (int i=0;i<capacity;i++) host[i]=static_cast<unsigned char>(i^(i>>13));
    for (int bytes:{8192,2236416,capacity}) {
        for (bool upload:{true,false}) {
            int repeats=std::max(8,std::min(512,(64<<20)/bytes));
            double us[7];
            for (int pass=-1;pass<7;pass++) {
                auto start=std::chrono::steady_clock::now();
                for (int j=0;j<repeats;j++) {
                    if (upload) check(cudaMemcpyAsync(device,host,bytes,cudaMemcpyHostToDevice,stream));
                    else check(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost,stream));
                }
                if (pass<0 && bytes==capacity) {
                    link_status(gpu);
                    link_status(gpu.parent_path());
                }
                check(cudaStreamSynchronize(stream));
                auto elapsed=std::chrono::steady_clock::now()-start;
                if (pass>=0) us[pass]=std::chrono::duration<double,std::micro>(elapsed).count()/repeats;
            }
            std::sort(us,us+7);
            std::printf("%s %d bytes, %d copies: %.3f us/copy, %.3f GB/s\n",
                        upload?"H2D":"D2H",bytes,repeats,us[3],bytes/us[3]/1000);
            if (upload) std::memset(host,0,bytes);
        }
        for (int i=0;i<bytes;i++) if (host[i]!=static_cast<unsigned char>(i^(i>>13))) {
            std::fprintf(stderr,"Round trip mismatch at byte %d\n",i);
            return 1;
        }
    }
    check(cudaStreamDestroy(stream));
    check(cudaFree(device));
    check(cudaFreeHost(host));
}
