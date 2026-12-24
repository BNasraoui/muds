// Test the internal handoff independently of the projection kernels.
#include "moe_split_gpu.h"
#include <ggml-cpu.h>
#include <gguf.h>
#include <omp.h>
#include "moe_bias.h"
#include "moe_q4.h"
#include "moe_merge.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

extern "C" void ggml_vec_swiglu_f32(int,float *,const float *,const float *);

namespace {
constexpr int layers=26;
struct Layer {
    std::vector<unsigned char> gate,up,down;
    float x[2048],mix[8],reference[8*2048],merged[2048];
};
Layer bank[layers];

void load(const char *path,SplitGPU *gpu,std::mt19937 &rng) {
    auto *gguf=gguf_init_from_file(path,{true,nullptr});
    assert(gguf);
    std::ifstream file(path,std::ios::binary);
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    auto q3=ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot;
    for (int l=0;l<layers;l++) {
        auto &a=bank[l];
        int stride=l<3?528:432;
        auto type=l<3?GGML_TYPE_Q5_K:GGML_TYPE_Q4_K;
        auto down=ggml_get_type_traits_cpu(type)->vec_dot;
        auto read=[&](const char *part,auto &dst,ggml_type expected,size_t size) {
            auto name="blk."+std::to_string(l)+".ffn_"+part+"_exps.weight";
            auto id=gguf_find_tensor(gguf,name.c_str());
            assert(id>=0 && gguf_get_tensor_type(gguf,id)==expected && gguf_get_tensor_size(gguf,id)==128*size);
            dst.resize(8*size);
            file.seekg(gguf_get_data_offset(gguf)+gguf_get_tensor_offset(gguf,id)+(l%16)*8*size);
            file.read(reinterpret_cast<char *>(dst.data()),dst.size());
            assert(file);
        };
        read("gate",a.gate,GGML_TYPE_Q3_K,768*880);
        read("up",a.up,GGML_TYPE_Q3_K,768*880);
        read("down",a.down,type,2048*stride);
        for (auto &v:a.x) v=(int(rng()%4097)-2048)*0.001f;
        for (auto &v:a.mix) v=(1+rng()%1000)*0.00025f;
        alignas(32) unsigned char q[8*292],p[3*292];
        quant(a.x,q,2048);
        for (int j=0;j<8;j++) {
            auto *g=a.gate.data()+j*768*880,*u=a.up.data()+j*768*880;
            const void *d=a.down.data()+j*2048*stride;
            split_upload(gpu,16*l+2*j,g);
            split_upload(gpu,16*l+2*j+1,u);
            down_upload(gpu,l,j,&d,1,true);
            float gate[768],up[768],y[768];
            for (int r=0;r<768;r++) {
                q3(2048,gate+r,0,g+880*r,0,q,0,1);
                q3(2048,up+r,0,u+880*r,0,q,0,1);
            }
            ggml_vec_swiglu_f32(768,y,gate,up);
            quant(y,p,768);
            for (int r=0;r<2048;r++)
                down(768,a.reference+j*2048+r,0,a.down.data()+(j*2048+r)*stride,0,p,0,1);
        }
        merge_experts(a.reference,a.mix,a.merged,1);
    }
    down_wait(gpu);
    gguf_free(gguf);
}

// Hold placement constant. Vary how many of eight routed experts have
// all three products in VRAM. No future routing or other requests.
double screen(SplitGPU *gpu,int hot,bool whole,int repeats,bool check) {
    alignas(64) float gate[8][768],up[8][768],y[8][768],out[8*2048],merged[2048];
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    auto q5=ggml_get_type_traits_cpu(GGML_TYPE_Q5_K)->vec_dot;
    auto *batch=split_batch(gpu);
    auto *jobs=down_batch(gpu)->jobs;
    auto start=std::chrono::steady_clock::now();
    #pragma omp parallel num_threads(4)
    {
        int t=omp_get_thread_num();
        assert(omp_get_num_threads()==4);
        alignas(32) unsigned char local[8*292],packed[3*292];
        for (int step=0;step<repeats*layers;step++) {
            int l=step%layers;
            auto &a=bank[l];
            auto *q=t?local:batch->input[0];
            quant(a.x,q,2048);
            if (!t && hot) {
                for (int j=0;j<hot;j++) {
                    batch->jobs[2*j]={16*l+2*j,0};
                    batch->jobs[2*j+1]={16*l+2*j+1,0};
                    batch->jobs[16+j]={j,0};
                }
                if (whole) whole_start(gpu,l,hot);
                else split_start(gpu,1,2*hot);
            }
            BiasInput x;
            x.pack(q);
            for (int j=hot;j<8;j++) for (int r=t*192;r<(t+1)*192;r++) {
                bias_row<1>(a.gate.data()+(j*768+r)*880,&x,gate[j]+r);
                bias_row<1>(a.up.data()+(j*768+r)*880,&x,up[j]+r);
            }
            if (!whole && !t && hot) {
                auto *result=split_finish(gpu);
                for (int j=0;j<hot;j++) {
                    memcpy(gate[j],result+1536*j,sizeof gate[j]);
                    memcpy(up[j],result+1536*j+768,sizeof up[j]);
                }
            }
            #pragma omp barrier
            for (int j=whole?hot:0;j<8;j++)
                ggml_vec_swiglu_f32(192,y[j]+192*t,gate[j]+192*t,up[j]+192*t);
            #pragma omp barrier
            if (!whole && !t && hot) {
                for (int j=0;j<hot;j++) {
                    jobs[j].slot=j;
                    quant(y[j],jobs[j].input,768);
                }
                down_start(gpu,l,hot,false);
            }
            for (int j=hot;j<8;j++) {
                quant(y[j],packed,768);
                auto *dst=out+2048*j;
                const unsigned char *src=packed;
                for (int r=t*512;r<(t+1)*512;r++) {
                    if (l<3) q5(768,dst+r,0,a.down.data()+(2048*j+r)*528,0,packed,0,1);
                    else q4_row<1>(a.down.data()+(2048*j+r)*432,&src,&dst,r);
                }
            }
            if (!t && hot) memcpy(out,split_finish(gpu),hot*2048*sizeof(float));
            #pragma omp barrier
            if (!t) {
                merge_experts(out,a.mix,merged,1);
                if (check) {
                    assert(!memcmp(out,a.reference,sizeof out));
                    assert(!memcmp(merged,a.merged,sizeof merged));
                }
            }
            #pragma omp barrier
        }
    }
    return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/(repeats*layers);
}
}

int main(int argc,char **argv) {
    ggml_cpu_init();
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::mt19937 rng(621);
    auto *gpu=split_create(16*layers,true,8);
    alignas(32) float pairs[16*768],activated[8*768],ref[768];
    alignas(32) unsigned char packed[3*292];
    int checked=0;
    for (int n:{1,2,5,8}) for (int trial=0;trial<64;trial++) {
        for (int j=0;j<n;j++) {
            auto *gate=pairs+1536*j,*up=gate+768;
            for (int k=0;k<768;k++) {
                gate[k]=(int(rng()%65537)-32768)*(trial%2?0.00025f:0.005f);
                up[k]=(int(rng()%4097)-2048)*0.001f;
                if (!trial) {
                    gate[k]=k<256?0.f:1.f;
                    up[k]=k%2?1.f:-1.f;
                }
            }
            split_batch(gpu)->jobs[16+j]={7-j,0};
        }
        whole_inspect(gpu,pairs,n,activated);
        for (int j=0;j<n;j++) {
            auto &job=down_batch(gpu)->jobs[j];
            assert(job.slot==7-j);
            ggml_vec_swiglu_f32(768,ref,pairs+1536*j,pairs+1536*j+768);
            for (int k=0;k<768;k++) if (memcmp(ref+k,activated+768*j+k,4)) {
                fprintf(stderr,"SwiGLU mismatch at %d: %a vs %a\n",k,ref[k],activated[768*j+k]);
                return 1;
            }
            memset(packed,0,sizeof packed);
            quant(ref,packed,768);
            if (memcmp(packed,job.input,sizeof packed)) {
                fprintf(stderr,"Q8_K mismatch at trial %d expert %d\n",trial,j);
                return 1;
            }
            checked+=768;
        }
    }
    printf("%d bitwise SwiGLU values and %d Q8_K blocks matched b8057\n",checked,checked/256);
    if (argc==2) {
        load(argv[1],gpu,rng);
        for (int h=0;h<=8;h++) for (bool whole:{false,true}) screen(gpu,h,whole,1,true);
        printf("Both paths matched %d down outputs and %d sums each\n",9*layers*8*2048,9*layers*2048);
        printf("pass hot split_us whole_us\n");
        for (int pass=0;pass<6;pass++) for (int i=0;i<=8;i++) {
            int hot=pass%2?8-i:i;
            double us[2];
            for (int j=0;j<2;j++) {
                int mode=(pass+j)%2;
                us[mode]=screen(gpu,hot,mode,16,false);
            }
            printf("%d %d %.3f %.3f\n",pass,hot,us[0],us[1]);
        }
    }
    split_destroy(gpu);
}
