// Separate diagnostic binary only. Back the large immutable model buffer
// with independently replaceable device pages. No changes to the GGUF.
#include "moe_pages.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>

namespace {
CUdeviceptr base=0;
size_t capacity=0;
constexpr size_t model_min=size_t(6)<<30;

void check(CUresult status) {
    if (status!=CUDA_SUCCESS) {
        const char *msg=nullptr;
        cuGetErrorString(status,&msg);
        fprintf(stderr,"Micro pages: %d %s\n",int(status),msg?msg:"");
        std::_Exit(EXIT_FAILURE);
    }
}

void map_page(CUdeviceptr ptr,bool host) {
    CUmemAllocationProp prop{};
    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type=host?CU_MEM_LOCATION_TYPE_HOST_NUMA:CU_MEM_LOCATION_TYPE_DEVICE;
    CUmemGenericAllocationHandle handle;
    check(cuMemCreate(&handle,page_bytes,&prop,0));
    check(cuMemMap(ptr,page_bytes,0,handle,0));
    check(cuMemRelease(handle));
}

void access(CUdeviceptr ptr,size_t bytes) {
    CUmemAccessDesc desc{};
    desc.location.type=CU_MEM_LOCATION_TYPE_DEVICE;
    desc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(cuMemSetAccess(ptr,bytes,&desc,1));
}
}

extern "C" cudaError_t cudaMalloc(void **result,size_t bytes) {
    static auto original=reinterpret_cast<cudaError_t (*)(void **,size_t)>(dlsym(RTLD_NEXT,"cudaMalloc"));
    if (!original) std::abort();
    if (bytes<model_min || !std::getenv("MOE_MAP")) return original(result,bytes);
    if (base || bytes>size_t(7)<<30) return cudaErrorInvalidValue;
    capacity=(bytes+page_bytes-1)/page_bytes*page_bytes;
    check(cuMemAddressReserve(&base,capacity,page_bytes,0,0));
    for (size_t i=0;i<capacity;i+=page_bytes) map_page(base+i,false);
    access(base,capacity);
    *result=reinterpret_cast<void *>(base);
    return cudaSuccess;
}

extern "C" cudaError_t cudaFree(void *p) {
    static auto original=reinterpret_cast<decltype(&cudaFree)>(dlsym(RTLD_NEXT,"cudaFree"));
    if (!original) std::abort();
    if (!base || reinterpret_cast<CUdeviceptr>(p)!=base) return original(p);
    check(cuCtxSynchronize());
    check(cuMemUnmap(base,capacity));
    check(cuMemAddressFree(base,capacity));
    base=0;
    return cudaSuccess;
}

size_t relocate_pages(const std::array<void *,3> &data,const std::array<bool,128> &cold,int *slots) {
    std::array<size_t,3> offsets{};
    for (int i=0;i<3;i++) {
        offsets[i]=reinterpret_cast<CUdeviceptr>(data[i])-base;
        if (!base || offsets[i]>=capacity || capacity-offsets[i]<128*(i==2?2048*432:768*880))
            throw std::runtime_error("Expert bank outside custom allocation");
    }
    auto layout=place_pages(offsets,cold);
    std::copy(layout.slot.begin(),layout.slot.end(),slots);
    if (layout.pages.empty()) return 0;
    CUdeviceptr scratch;
    check(cuMemAlloc(&scratch,page_bytes));
    for (int i=0;i<128;i++) if (i<slots[i]) {
        for (int j=0;j<3;j++) {
            size_t bytes=j==2?2048*432:768*880;
            auto a=base+offsets[j]+i*bytes,b=base+offsets[j]+slots[i]*bytes;
            check(cuMemcpyDtoD(scratch,a,bytes));
            check(cuMemcpyDtoD(a,b,bytes));
            check(cuMemcpyDtoD(b,scratch,bytes));
        }
    }
    for (auto offset:layout.pages) {
        auto ptr=base+offset;
        check(cuMemcpyDtoD(scratch,ptr,page_bytes));
        check(cuCtxSynchronize());
        check(cuMemUnmap(ptr,page_bytes));
        map_page(ptr,true);
        access(ptr,page_bytes);
        check(cuMemcpyDtoD(ptr,scratch,page_bytes));
    }
    check(cuCtxSynchronize());
    check(cuMemFree(scratch));
    return layout.pages.size()*page_bytes;
}
