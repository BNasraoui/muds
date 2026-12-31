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

#ifdef MICRO_ROUTED
template<class W>
void routed(std::mt19937 &rng) {
    constexpr bool down=sizeof(W)==144;
    constexpr int n=down?2048:768,stride=down?32:64;
    std::vector<W> weights(16*6144);
    for (auto &w:weights) {
        auto *p=reinterpret_cast<unsigned char *>(&w);
        for (size_t i=0;i<sizeof(w);i++) p[i]=rng();
        w.d=__float2half((int(rng()%1024)-512)*1.e-6f);
        if constexpr (down) w.m=__float2half((int(rng()%1024)-512)*1.e-6f);
    }
    W *matrix;
    Q8 *x;
    float *out;
    int *ids;
    check(cudaMalloc(&matrix,weights.size()*sizeof(W)));
    check(cudaMalloc(&x,32*stride*sizeof(Q8)));
    check(cudaMalloc(&out,32*n*4));
    check(cudaMalloc(&ids,4*128*4));
    check(cudaMemcpy(matrix,weights.data(),weights.size()*sizeof(W),cudaMemcpyHostToDevice));
    std::vector<float> ref(32*n),actual(32*n);
    Q8 inputs[32*stride]{};
    for (auto &a:inputs) {
        a.d=__float2half((int(rng()%1024)-512)*1.e-5f);
        for (int &v:a.q) v=rng();
    }
    check(cudaMemcpy(x,inputs,sizeof(inputs),cudaMemcpyHostToDevice));
    for (int step=0;step<8;step++) {
        int picks[4*128]{};
        for (int t=0;t<4;t++) for (int j=0;j<8;j++)
            picks[t*128+j]=(t*step+((j+3*t)%8))%16;
        check(cudaMemcpy(ids,picks,sizeof(picks),cudaMemcpyHostToDevice));
        for (int t=0;t<4;t++) {
            if constexpr (down)
                micro_tail<16><<<dim3(256,8),128>>>(matrix,x+stride*t*8,ids+128*t,out+n*8*t);
            else for (int j=0;j<8;j++)
                grouped_gate<8,2,true,false><<<n/8,256>>>(matrix+picks[t*128+j]*6144,nullptr,
                                                           x+stride*t,nullptr,out+n*(8*t+j));
        }
        check(cudaMemcpy(ref.data(),out,32*n*4,cudaMemcpyDeviceToHost));
        check(cudaMemset(out,0xff,32*n*4));
        multi_routed<<<dim3(n/(down?16:8),32),256>>>(matrix,x,ids,out);
        check(cudaGetLastError());
        check(cudaMemcpy(actual.data(),out,32*n*4,cudaMemcpyDeviceToHost));
        require(!memcmp(ref.data(),actual.data(),32*n*4),"routed group mismatch");
    }
    printf("%d exact routed results, block bytes %zu\n",8*32*n,sizeof(W));
    check(cudaFree(ids));
    check(cudaFree(out));
    check(cudaFree(x));
    check(cudaFree(matrix));
}
#endif

#ifdef MICRO_FUSED
template<class W,int blocks,int n,int T>
void compare_wide(std::mt19937 &rng) {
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
    constexpr int width=T*2,stride=8*blocks;
    check(cudaMalloc(&matrix,weights.size()*sizeof(W)));
    check(cudaMalloc(&x,width*stride*sizeof(Q8)));
    check(cudaMalloc(&out,width*n*4));
    check(cudaMemcpy(matrix,weights.data(),weights.size()*sizeof(W),cudaMemcpyHostToDevice));
    std::vector<float> ref(width*n),actual(width*n);
    std::vector<Q8> inputs(width*stride);
    for (int j=0;j<width*stride;j++) {
        auto &a=inputs[j];
        a.d=__float2half(j<stride?0.f:(int(rng()%1024)-512)*1.e-5f);
        for (int &v:a.q) v=rng();
    }
    check(cudaMemcpy(x,inputs.data(),inputs.size()*sizeof(Q8),cudaMemcpyHostToDevice));
    for (int t=0;t<width;t++) {
        if constexpr (sizeof(W)==110)
            grouped_gate<8,2,true,false><<<n/8,256>>>(matrix,nullptr,x+stride*t,nullptr,out+n*t);
        else
            staged_dense<blocks,4,4><<<n/4,128>>>(matrix,x+stride*t,nullptr,out+n*t);
    }
    check(cudaMemcpy(ref.data(),out,width*n*4,cudaMemcpyDeviceToHost));
    check(cudaMemset(out,0xff,width*n*4));
    multi_dense_wide<T,blocks><<<dim3(n/8,width/T),256>>>(matrix,x,out);
    check(cudaGetLastError());
    check(cudaMemcpy(actual.data(),out,width*n*4,cudaMemcpyDeviceToHost));
    require(!memcmp(ref.data(),actual.data(),width*n*4),"wide dense mismatch");
    printf("%d exact wide(T=%d) outputs, block bytes %zu\n",width*n,T,sizeof(W));
    check(cudaFree(out));
    check(cudaFree(x));
    check(cudaFree(matrix));
}

void test_fused_moe(std::mt19937 &rng) {
    // 128 experts would be large to synthesize; map into 16 active experts
    // with high overlap (cnt up to 24+ at width=32) to exercise multi-tile loops.
    constexpr int E=128;
    std::vector<Q3> up_h(E*6144),gate_h(E*6144);
    std::vector<Q4> down_h(E*6144);
    auto fill_q3=[&](std::vector<Q3> &v) {
        for (size_t i=0;i<16*6144;i++) {
            auto *p=reinterpret_cast<unsigned char *>(&v[i]);
            for (size_t k=0;k<sizeof(Q3);k++) p[k]=rng();
            v[i].d=__float2half((int(rng()%1024)-512)*1.e-6f);
        }
    };
    fill_q3(up_h);
    fill_q3(gate_h);
    for (size_t i=0;i<16*6144;i++) {
        auto *p=reinterpret_cast<unsigned char *>(&down_h[i]);
        for (size_t k=0;k<sizeof(Q4);k++) p[k]=rng();
        down_h[i].d=__float2half((int(rng()%1024)-512)*1.e-6f);
        down_h[i].m=__float2half((int(rng()%1024)-512)*1.e-6f);
    }
    Q3 *up_d,*gate_d;
    Q4 *down_d;
    float *in_d,*glu_d,*out_d;
    int *ids_d;
    Q8 *q_in_d,*q_mid_pad_d;
    check(cudaMalloc(&up_d,up_h.size()*sizeof(Q3)));
    check(cudaMalloc(&gate_d,gate_h.size()*sizeof(Q3)));
    check(cudaMalloc(&down_d,down_h.size()*sizeof(Q4)));
    check(cudaMalloc(&in_d,64*2048*sizeof(float)));
    check(cudaMalloc(&glu_d,64*8*768*sizeof(float)));
    check(cudaMalloc(&out_d,64*8*2048*sizeof(float)));
    check(cudaMalloc(&ids_d,64*128*sizeof(int)));
    check(cudaMalloc(&q_in_d,64*64*sizeof(Q8)));
    check(cudaMalloc(&q_mid_pad_d,64*8*32*sizeof(Q8)));
    check(cudaMemcpy(up_d,up_h.data(),up_h.size()*sizeof(Q3),cudaMemcpyHostToDevice));
    check(cudaMemcpy(gate_d,gate_h.data(),gate_h.size()*sizeof(Q3),cudaMemcpyHostToDevice));
    check(cudaMemcpy(down_d,down_h.data(),down_h.size()*sizeof(Q4),cudaMemcpyHostToDevice));
    std::vector<float> in_h(64*2048);
    for (float &f:in_h) f=(int(rng()%2048)-1024)*1.e-3f;
    check(cudaMemcpy(in_d,in_h.data(),in_h.size()*sizeof(float),cudaMemcpyHostToDevice));
    for (int width:{4,8,16,32,64}) {
        std::vector<int> picks(width*128,0);
        for (int t=0;t<width;t++) for (int j=0;j<8;j++) {
            // Concentrate on 16 experts so counts hit 1..32+ across tiles.
            picks[t*128+j]=(j==0?0:(j==1?(t%3+1):(t*3+j*2)%16));
            // Ensure distinct 8 experts per token.
            if (j>=2) picks[t*128+j]=(j+(t%8))%16;
        }
        // Make sure all 8 per token are strictly distinct:
        for (int t=0;t<width;t++) {
            int base=(t%3==0)?0:(t%8);
            for (int j=0;j<8;j++) picks[t*128+j]=(base+j)%16;
        }
        check(cudaMemcpy(ids_d,picks.data(),picks.size()*sizeof(int),cudaMemcpyHostToDevice));
        std::vector<float> ref(width*8*2048),actual(width*8*2048);
        // Reference: single-position micro_gate<1> + micro_tail<16>
        moe_quant_q8_1<<<dim3(8,width),256>>>(in_d,q_in_d,2048);
        for (int t=0;t<width;t++) {
            micro_gate<1><<<dim3(768,8),32>>>(up_d,gate_d,q_in_d+t*64,ids_d+t*128,glu_d+t*8*768);
        }
        check(cudaMemset(q_mid_pad_d,0,width*8*32*sizeof(Q8)));
        for (int r=0;r<width*8;r++) {
            moe_quant_q8_1<<<dim3(3,1),256>>>(glu_d+r*768,q_mid_pad_d+r*32,768);
        }
        for (int t=0;t<width;t++) {
            micro_tail<16><<<dim3(256,8),128>>>(down_d,q_mid_pad_d+t*8*32,ids_d+t*128,out_d+t*8*2048);
        }
        check(cudaMemcpy(ref.data(),out_d,ref.size()*sizeof(float),cudaMemcpyDeviceToHost));
        check(cudaMemset(glu_d,0xff,width*8*768*sizeof(float)));
        check(cudaMemset(out_d,0xff,width*8*2048*sizeof(float)));
        fused_stream=nullptr;
        moe_fused_run(up_d,gate_d,down_d,in_d,ids_d,width,128,glu_d,out_d);
        check(cudaMemcpy(actual.data(),out_d,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
        require(!memcmp(ref.data(),actual.data(),ref.size()*sizeof(float)),"fused MoE mismatch");
        printf("width=%d: %zu exact fused MoE outputs\n",width,ref.size());
    }
    check(cudaFree(q_mid_pad_d));
    check(cudaFree(q_in_d));
    check(cudaFree(ids_d));
    check(cudaFree(out_d));
    check(cudaFree(glu_d));
    check(cudaFree(in_d));
    check(cudaFree(down_d));
    check(cudaFree(gate_d));
    check(cudaFree(up_d));
}
#endif

int main() {
    std::mt19937 rng(736);
    compare<Q3,8,4096>(rng);
    compare<Q3,8,512>(rng);
    compare<Q4,8,512>(rng);
    compare<Q4,16,2048>(rng);
    compare<Q6,8,151936>(rng);
#ifdef MICRO_ROUTED
    routed<Q3>(rng);
    routed<Q4>(rng);
#endif
#ifdef MICRO_FUSED
    compare_wide<Q3,8,4096,4>(rng);
    compare_wide<Q3,8,4096,8>(rng);
    compare_wide<Q3,8,4096,16>(rng);
    compare_wide<Q3,8,512,16>(rng);
    compare_wide<Q4,8,512,8>(rng);
    compare_wide<Q4,8,512,16>(rng);
    compare_wide<Q4,16,2048,4>(rng);
    compare_wide<Q4,16,2048,8>(rng);
    compare_wide<Q4,16,2048,16>(rng);
    compare_wide<Q6,8,151936,8>(rng);
    compare_wide<Q6,8,151936,16>(rng);
    test_fused_moe(rng);
#endif
}
