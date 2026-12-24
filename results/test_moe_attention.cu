// Compare partial output vectors and softmax metadata before the stock
// b8057 combine kernel. Single-position grouped attention on sm_61 only.
#include <ggml-cuda.h>
#include <ggml-alloc.h>
#include <cuda_fp16.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <vector>
#include "moe_attention.cuh"

static int checked=0,length=0;
static void check(cudaError_t rc) {
    if (rc!=cudaSuccess) {
        fprintf(stderr,"%s\n",cudaGetErrorString(rc));
        std::exit(1);
    }
}

extern "C" cudaError_t cudaLaunchKernel(const void *fn,dim3 grid,dim3 block,void **args,size_t sm,cudaStream_t stream) {
    using Launch=cudaError_t (*)(const void *,dim3,dim3,void **,size_t,cudaStream_t);
    static auto launch=reinterpret_cast<Launch>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    assert(launch);
    auto rc=launch(fn,grid,block,args,sm,stream);
    if (rc!=cudaSuccess || grid.x!=1 || grid.z!=4 || block.x!=32) return rc;
    const char *name;
    check(cudaFuncGetName(&name,fn));
    if (strcmp(name,micro_attention::symbol)) return rc;
    auto work=micro_attention::decode(args);
    printf("live %d kv %d splits %u warps %u\n",length,work.tokens,grid.y,block.y);
    if (!work.supports(grid)) return rc;
    size_t count=32*grid.y;
    std::vector<float> ref(count*130),got(count*130);
    auto read=[&](auto &v) {
        check(cudaMemcpyAsync(v.data(),work.out,count*128*4,cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(v.data()+count*128,work.meta,count*8,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
    };
    read(ref);
    for (int mode=1;mode<=3;mode++) {
        check(cudaMemsetAsync(work.out,255,count*128*4,stream));
        check(cudaMemsetAsync(work.meta,255,count*8,stream));
        micro_attention::run(work,mode,stream);
        check(cudaGetLastError());
        read(got);
        for (size_t i=0;i<got.size();i++) if (memcmp(&got[i],&ref[i],4)) {
            fprintf(stderr,"mode %d index %zu: got %a expected %a; meta %a %a vs %a %a\n",
                    mode,i,got[i],ref[i],got[count*128],got[count*128+1],ref[count*128],ref[count*128+1]);
            std::exit(1);
        }
        checked+=int(got.size());
    }
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int pass=0;pass<2;pass++) for (int i=0;i<4;i++) {
        int k=pass?3-i:i;
        check(cudaEventRecord(a,stream));
        for (int j=0;j<500;j++) {
            if (k) micro_attention::run(work,k,stream);
            else check(launch(fn,grid,block,args,sm,stream));
        }
        check(cudaEventRecord(b,stream));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms,a,b));
        printf("mode %d %.3f us\n",k,2*ms);
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return cudaSuccess;
}

int main() {
    std::mt19937 rng(218);
    auto backend=ggml_backend_cuda_init(0);
    assert(backend);
    for (int n:{1,37,64,99,127,128,193,256,257,510,763,1024,2048}) {
        length=n;
        int kv=(n+255)/256*256;
        auto ctx=ggml_init({1<<20,nullptr,true});
        auto q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,1,32);
        auto k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,128,4,kv);
        auto v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,128,4,kv);
        auto mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,kv,1);
        auto op=ggml_flash_attn_ext(ctx,q,ggml_permute(ctx,k,0,2,1,3),ggml_permute(ctx,v,0,2,1,3),
                                    mask,1.f/sqrtf(128.f),0,0);
        ggml_flash_attn_ext_set_prec(op,GGML_PREC_F32);
        auto graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,op);
        auto pool=ggml_backend_alloc_ctx_tensors(ctx,backend);
        auto sample=[&](){return float(int(rng()%65536)-32768)/16384;};
        float query[4096];
        for (float &x:query) x=sample();
        ggml_backend_tensor_set(q,query,0,sizeof(query));
        std::vector<__half> data(512*kv);
        for (auto t:{k,v}) {
            for (auto &x:data) x=__float2half(sample());
            ggml_backend_tensor_set(t,data.data(),0,ggml_nbytes(t));
        }
        for (int i=0;i<kv;i++) data[i]=__float2half(i<n?0.f:-INFINITY);
        ggml_backend_tensor_set(mask,data.data(),0,ggml_nbytes(mask));
        assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
        ggml_backend_buffer_free(pool);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    assert(checked>=8*4*32*130*3);
    printf("%d bitwise matched attention values\n",checked);
}
