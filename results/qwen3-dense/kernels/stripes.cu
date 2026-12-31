#define HIDDEN 4096
#define HEADS 32
#define FF 12288
#define Q5 1
#include "../gpu/kernels.cu"

// Align the five signed bits at the high end of each byte. An integer
// dot is then exactly eight times the old dot. Compensate once per input
// group, keeping every partial sum and the final butterfly in order.
struct Stripe {
    int4 pair[384][2];
    float scale[384];
};
extern "C" __global__ void interleave(const Quant *src,Stripe *dst,int blocks) {
    int b=128*blockIdx.x+threadIdx.x,t=blockIdx.y;
    auto &q=src[t];
    #pragma unroll
    for (int k=0;k<2;k++) {
        const int *p=q.words+b+k*4*stride;
        dst[t].pair[b][k]=make_int4(p[0],p[stride],p[2*stride],p[3*stride]);
    }
    dst[t].scale[b]=q.scale[b]*0.125f;
}

extern "C" __global__ void align5(const unsigned *w,unsigned *dst,int plane) {
    int i=blockIdx.x*128+threadIdx.x;
    unsigned a[4];
    #pragma unroll
    for (int j=0;j<4;j++) {
        unsigned v=w[i+j*plane];
        a[j]=((v<<3)&0x78787878u)|((v>>5)&0x07070707u)|((v<<3)&0x80808080u);
    }
    reinterpret_cast<uint4 *>(dst)[i]=make_uint4(a[0],a[1],a[2],a[3]);
    dst[4*plane+i]=w[4*plane+i];
}

template<int T,int R,int B,int Form>
__device__ __forceinline__ void stripes(const unsigned short *__restrict__ d,
        const unsigned *__restrict__ w,const Stripe *__restrict__ x,float *__restrict__ y,
        int rows,int pitch,int n) {
    int row=(blockIdx.y*blockDim.x+threadIdx.x)/32*R,lane=threadIdx.x%32;
    int first=blockIdx.x*T;
    float acc[T][R]={};
    #pragma unroll 1
    for (int b=lane;b<B;b+=32) {
        int a[R][8];
        float s[R];
        #pragma unroll
        for (int r=0;r<R;r++) {
            int i=(row+r)*B+b;
            uint4 v=reinterpret_cast<const uint4 *>(w)[i];
            unsigned words[]={v.x,v.y,v.z,v.w};
            unsigned signs=w[4*rows*B+i];
            s[r]=from_half(d[i]);
            #pragma unroll
            for (int j=0;j<4;j++) {
                unsigned p=words[j];
                a[r][j]=(p&0x78787878u)|((signs<<(7-j))&0x80808080u);
                unsigned hi=((p<<4)&0x70707070u)|((p>>4)&0x08080808u);
                a[r][j+4]=hi|((signs<<(3-j))&0x80808080u);
            }
        }
        #pragma unroll
        for (int t=0;t<T;t++) {
            auto &in=x[first+t];
            int4 u=in.pair[b][0],v=in.pair[b][1];
            int z[]={u.x,u.y,u.z,u.w,v.x,v.y,v.z,v.w};
            #pragma unroll
            for (int r=0;r<R;r++) {
                int dot=0;
                #pragma unroll
                for (int j=0;j<8;j++) {
                    int k=Form&1?(j/2+4*(j%2)):j;
                    asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(dot):"r"(a[r][k]),"r"(z[k]),"r"(dot));
                }
                acc[t][r]=fmaf(float(dot),s[r]*in.scale[b],acc[t][r]);
            }
        }
    }
    #pragma unroll
    for (int t=0;t<T;t++) {
        if (Form&2) {
            #pragma unroll
            for (int k=1;k<R;k*=2) {
                int mask=16/k;
                #pragma unroll
                for (int r=0;r<R/(2*k);r++) {
                    float a=acc[t][2*r],b=acc[t][2*r+1];
                    float other=__shfl_xor_sync(0xffffffff,lane&mask?a:b,mask);
                    acc[t][r]=(lane&mask?b:a)+other;
                }
            }
            float value=acc[t][0];
            #pragma unroll
            for (int m=16/R;m;m>>=1) value+=__shfl_xor_sync(0xffffffff,value,m);
            if (!(lane%(32/R)) && first+t<n) y[(first+t)*pitch+row+__brev(lane)/134217728u]=value;
        } else {
            #pragma unroll
            for (int r=0;r<R;r++) {
                float value=warp_reduce(acc[t][r]);
                if (!lane && first+t<n) y[(first+t)*pitch+row+r]=value;
            }
        }
    }
}
#define STRIPE(T,R,B,W,F) \
extern "C" __global__ __launch_bounds__(128,W) void stripe_##T##_##R##_##B##_##W##_##F( \
        const unsigned short *d,const unsigned *w,const Stripe *x,float *y,int blocks,int rows,int pitch,int n) { \
    stripes<T,R,B,F>(d,w,x,y,rows,pitch,n); \
}
#define FORMS(T,R,B,W) STRIPE(T,R,B,W,0) STRIPE(T,R,B,W,1) STRIPE(T,R,B,W,2) STRIPE(T,R,B,W,3)
#define VARIANTS(B) FORMS(16,4,B,3) FORMS(16,4,B,2) FORMS(16,2,B,4) FORMS(12,4,B,3) \
    FORMS(8,4,B,4) FORMS(8,4,B,3) FORMS(8,8,B,2)
VARIANTS(128)
VARIANTS(384)
