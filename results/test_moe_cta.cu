#include "moe_gate.cu"
#include <random>
#include <vector>

// Unselected shapes are instantiated only by the standalone screen.
static void cta_query(int k,int n,const Q3 *w,const Q8 *q,float *out,cudaStream_t s) {
    if (k==1) grouped_gate<1,4,false,false><<<n,32,0,s>>>(w,nullptr,q,nullptr,out);
    if (k==2) grouped_gate<4,1,false,false><<<n/4,128,0,s>>>(w,nullptr,q,nullptr,out);
    if (k==3) grouped_gate<4,4,true,false><<<n/4,128,0,s>>>(w,nullptr,q,nullptr,out);
    if (k==4) grouped_gate<8,2,true,false><<<n/8,256,0,s>>>(w,nullptr,q,nullptr,out);
}

static void cta_gate(int k,const Q3 *up,const Q3 *gate,const Q8 *q,const int *ids,float *out,cudaStream_t s) {
    if (k==1) grouped_gate<4,4,false><<<dim3(192,8),128,0,s>>>(up,gate,q,ids,out);
    if (k==2) grouped_gate<4,1,false><<<dim3(192,8),128,0,s>>>(up,gate,q,ids,out);
    if (k==3) grouped_gate<4,4,true><<<dim3(192,8),128,0,s>>>(up,gate,q,ids,out);
    if (k==4) grouped_gate<8,2,true><<<dim3(96,8),256,0,s>>>(up,gate,q,ids,out);
}

int main() {
    std::mt19937 rng(934);
    std::vector<Q3> rows(2*8*768*8);
    for (auto &row:rows) {
        for (auto &v:row.bits) v=rng();
        for (auto &v:row.sign) v=rng();
        for (auto &v:row.scales) v=rng();
        row.d=__float2half((int(rng()%1024)-512)*1.e-6f);
    }
    Q3 *w;
    Q8 *q;
    int *ids;
    float *out;
    check(cudaMalloc(&w,rows.size()*sizeof(Q3)));
    check(cudaMalloc(&q,64*sizeof(Q8)));
    check(cudaMalloc(&ids,8*sizeof(int)));
    check(cudaMalloc(&out,8*768*sizeof(float)));
    check(cudaMemcpy(w,rows.data(),rows.size()*sizeof(Q3),cudaMemcpyHostToDevice));
    auto *gate=w+rows.size()/2;
    auto run=[&](int k) {
        if (!k) micro_gate<1><<<dim3(768,8),32>>>(w,gate,q,ids,out);
        else cta_gate(k,w,gate,q,ids,out,nullptr);
        check(cudaGetLastError());
    };
    int checked=0;
    for (int t=0;t<24;t++) {
        Q8 input[64];
        int order[8];
        for (auto &x:input) {
            x.d=__float2half(t?(int(rng()%1024)-512)*1.e-5f:0);
            x.sum=__float2half(0);
            for (auto &v:x.q) v=rng();
        }
        for (int j=0;j<8;j++) order[j]=(j*5+t)%8;
        check(cudaMemcpy(q,input,sizeof(input),cudaMemcpyHostToDevice));
        check(cudaMemcpy(ids,order,sizeof(order),cudaMemcpyHostToDevice));
        float expected[8*768],actual[8*768];
        run(0);
        check(cudaMemcpy(expected,out,sizeof(expected),cudaMemcpyDeviceToHost));
        for (int k=1;k<=4;k++) {
            check(cudaMemset(out,0xff,sizeof(actual)));
            run(k);
            check(cudaMemcpy(actual,out,sizeof(actual),cudaMemcpyDeviceToHost));
            for (int r=0;r<8*768;r++) {
                if (memcmp(expected+r,actual+r,4)) {
                    fprintf(stderr,"variant %d trial %d row %d expected %a got %a\n",k,t,r,expected[r],actual[r]);
                    return 1;
                }
                ++checked;
            }
        }
    }
    printf("%d exact gate outputs\n",checked);
    for (int n:{512,4096}) {
        std::vector<float> expected(n),actual(n);
        for (int k=0;k<=4;k++) {
            if (!k) micro_dense<3,8><<<n/4,128>>>(w,q,nullptr,out);
            else cta_query(k,n,w,q,out,nullptr);
            check(cudaGetLastError());
            check(cudaMemcpy(actual.data(),out,n*4,cudaMemcpyDeviceToHost));
            if (!k) expected=actual;
            else require(!memcmp(actual.data(),expected.data(),n*4),"CTA query mismatch");
            check(cudaMemset(out,0xff,n*4));
        }
    }
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int pass=0;pass<4;pass++) for (int j=0;j<5;j++) {
        int k=pass%2?4-j:j;
        check(cudaEventRecord(a));
        for (int i=0;i<500;i++) run(k);
        check(cudaEventRecord(b));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms,a,b));
        printf("variant %d: %.3f us/launch\n",k,ms*2);
    }
    for (int pass=0;pass<4;pass++) for (int j=0;j<5;j++) {
        int k=pass%2?4-j:j;
        check(cudaEventRecord(a));
        for (int i=0;i<500;i++) for (int n:{4096,512}) {
            if (!k) micro_dense<3,8><<<n/4,128>>>(w,q,nullptr,out);
            else cta_query(k,n,w,q,out,nullptr);
        }
        check(cudaEventRecord(b));
        check(cudaEventSynchronize(b));
        float ms;
        check(cudaEventElapsedTime(&ms,a,b));
        printf("Q+K %d: %.3f us/pair\n",k,ms*2);
    }
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaFree(w));
    check(cudaFree(q));
    check(cudaFree(ids));
    check(cudaFree(out));
}
