#include <cassert>
#include <bit>
#include <cuda.h>
#include <random>
#include <vector>
#include <algorithm>
#include <stdexcept>

struct Winner { float value; int id; };

static void merge_winners(std::vector<int> &ids,int prefix,const std::vector<Winner> &groups,
                          int stride,float gap,int vocab) {
    for (auto row=groups.begin();row!=groups.end();row+=stride) {
        auto top=std::max_element(row,row+stride,[](auto a,auto b){return a.value<b.value;});
        for (auto it=row;it!=row+stride;it++) {
            if (it->id<0 || it->id>=vocab) throw std::runtime_error("Invalid winner");
            if (it->id>=prefix && it->value>=top->value-gap) ids.push_back(it->id);
        }
    }
    std::sort(ids.begin()+prefix,ids.end());
    ids.erase(std::unique(ids.begin()+prefix,ids.end()),ids.end());
}

static void check(CUresult status) {
    const char *message=nullptr;
    if (status==CUDA_SUCCESS) return;
    cuGetErrorString(status,&message);
    throw std::runtime_error(message?message:"CUDA failure");
}

int main() {
    // Two target rows with duplicates and tied maxima. Keep winners
    // within the gap on their own row only, never an absolute cutoff.
    std::vector<int> ids{0,1,2,3,14,15};
    std::vector<Winner> groups{{10,4},{5,6},{3,8},{9,3},
                               {-5,8},{-8,9},{-5,4},{-6,10}};
    merge_winners(ids,4,groups,4,2.f,16);
    assert((ids==std::vector<int>{0,1,2,3,4,8,10,14,15}));
    groups[1]={10,16};
    bool invalid=false;
    try { merge_winners(ids,4,groups,4,2.f,16); }
    catch (const std::runtime_error &) { invalid=true; }
    assert(invalid);

    check(cuInit(0));
    CUcontext ctx;
    check(cuDevicePrimaryCtxRetain(&ctx,0));
    check(cuCtxSetCurrent(ctx));
    CUmodule module;
    check(cuModuleLoad(&module,"out/carry.cubin"));
    CUfunction collect,compact,map,extras;
    check(cuModuleGetFunction(&collect,module,"collect"));
    check(cuModuleGetFunction(&compact,module,"compact_ids"));
    check(cuModuleGetFunction(&map,module,"map_choices"));
    CUmodule fan;
    check(cuModuleLoad(&fan,"out/fan.cubin"));
    check(cuModuleGetFunction(&extras,fan,"extra_choices"));
    constexpr int vocab=151936,blocks=(vocab+255)/256;
    CUdeviceptr mask,rows,index,count;
    check(cuMemAlloc(&mask,vocab/8));
    check(cuMemAlloc(&rows,32*blocks*sizeof(Winner)));
    check(cuMemAlloc(&index,vocab*4));
    check(cuMemAlloc(&count,4));
    std::mt19937 rng(1070);
    // The top four can all belong to one thread. Also test ties, ragged
    // strides and the duplicate padding at the end of the draft shortlist.
    for (int n:{1,2,3,4}) {
        int width=1040;
        std::vector<float> logits(n*width,-2);
        std::vector<int> state(65,-1),v(width);
        for (int i=0;i<width;i++) v[i]=3*std::min(i,1024);
        for (int i=0;i<n;i++) {
            auto p=logits.begin()+i*width;
            state[i]=i;
            state[32+i]=i+256;
            p[i]=10;
            p[i+256]=9;
            p[i+512]=p[i+768]=8;
            std::fill(p+1024,p+width,8.5f);
        }
        check(cuMemcpyHtoD(rows,logits.data(),logits.size()*4));
        check(cuMemcpyHtoD(index,v.data(),width*4));
        check(cuMemcpyHtoD(mask,state.data(),state.size()*4));
        void *args[]={&rows,&mask,&index,&width};
        check(cuLaunchKernel(extras,n,1,1,256,1,1,0,nullptr,args,nullptr));
        check(cuMemcpyDtoH(state.data(),mask,state.size()*4));
        for (int i=0;i<n;i++) {
            assert(state[48+i]==3*1024 && state[52+i]==3*(i+512));
            assert(state[56+i]==std::bit_cast<int>(1.5f) && state[60+i]==std::bit_cast<int>(2.f));
        }
        assert(state[64]==-1);
    }
    for (int run=0;run<2;run++) {
        std::vector<unsigned> bits(vocab/32);
        ids.clear();
        for (int i=0;i<vocab;i++) if (i<2048 || i>=vocab-1024 || rng()%1000==0) {
            bits[i/32]|=1u<<(i%32);
            ids.push_back(i);
        }
        check(cuMemcpyHtoD(mask,bits.data(),vocab/8));
        for (int n : {1,4,11,16,32}) {
            groups.resize(n*blocks);
            for (int i=0;i<n*blocks;i++)
                groups[i]={float(int(rng()%5000)-2500)/100.f,int(i%blocks*256+rng()%(i%blocks==blocks-1?128:256))};
            float gap=run?4.f:15.f;
            merge_winners(ids,2048,groups,blocks,gap,vocab);
            check(cuMemcpyHtoD(rows,groups.data(),groups.size()*sizeof(Winner)));
            void *args[]={&rows,&mask,&gap};
            check(cuLaunchKernel(collect,n,1,1,256,1,1,0,nullptr,args,nullptr));
            void *pack[]={&mask,&index,&count};
            check(cuLaunchKernel(compact,1,1,1,256,1,1,0,nullptr,pack,nullptr));
            int size;
            check(cuMemcpyDtoH(&size,count,4));
            assert(size==int((ids.size()+15)/16*16));
            std::vector<int> actual(size);
            check(cuMemcpyDtoH(actual.data(),index,size*4));
            assert(std::equal(ids.begin(),ids.end(),actual.begin()));
            assert(std::all_of(actual.begin()+ids.size(),actual.end(),[&](int x){return x==ids.back();}));
            std::vector<int> state(48,-1);
            for (auto &s:state) s=rng()%size;
            check(cuMemcpyHtoD(rows,state.data(),192));
            void *args_map[]={&rows,&index,&size};
            check(cuLaunchKernel(map,2,1,1,15,1,1,0,nullptr,args_map,nullptr));
            std::vector<int> output(48);
            check(cuMemcpyDtoH(output.data(),rows,192));
            for (int i=0;i<48;i++)
                assert(output[i]==(i<15 || (i>=32 && i<47)?actual[state[i]]:state[i]));
        }
    }
}
