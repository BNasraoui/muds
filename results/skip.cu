// Experimental 8B FFN down projection. The two nibble halves share a
// weight load. Elide it only if BOTH four-byte operands are exactly zero.
constexpr int stride = 384;
struct Quant {
    float scale[stride];
    int words[8][stride];
    int sum[stride];
};

template<int Bits, int Checks>
__device__ __forceinline__ void down(const unsigned short *d, const unsigned *w,
                                     const Quant *x, float *y) {
    constexpr int plane = 4096*stride;
    int row = (blockIdx.x*4 + threadIdx.x/32)*2;
    int lane = threadIdx.x%32;
    float acc[2] = {};
    for (int b=lane; b<stride; b+=32) {
        int dot[2][2] = {};
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int lo = x->words[j][b], hi = x->words[j+4][b];
            if (j < Checks && !(lo | hi)) continue;
            #pragma unroll
            for (int r=0; r<2; ++r) {
                int i = (row+r)*stride + b;
                unsigned pair = w[i+j*plane];
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    unsigned a = (pair >> (4*h)) & 0x0f0f0f0fu;
                    if (Bits == 5) {
                        a |= ((w[i+4*plane] >> (j+4*h)) & 0x01010101u)*0xf0u;
                    } else {
                        unsigned sign = (w[i+(4+h)*plane] >> (2*j)) & 0x03030303u;
                        a |= (sign<<4) | ((sign & 0x02020202u)*0x60u);
                    }
                    int &v = dot[r][Bits == 6 ? h : 0];
                    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(h ? hi : lo), "r"(v));
                }
            }
        }
        #pragma unroll
        for (int r=0; r<2; ++r) {
            int i = (row+r)*stride+b;
            unsigned meta = Bits == 6 ? reinterpret_cast<const unsigned *>(d)[i] : d[i];
            float base;
            asm("cvt.f32.f16 %0, %1;" : "=f"(base) : "h"((unsigned short)meta));
            float scale = Bits == 6 ? base*(signed char)(meta>>16) : base;
            acc[r] = fmaf(float(dot[r][0]), scale*x->scale[b], acc[r]);
            if (Bits == 6)
                acc[r] = fmaf(float(dot[r][1]), (base*(signed char)(meta>>24))*x->scale[b], acc[r]);
        }
    }
    #pragma unroll
    for (int r=0; r<2; ++r) {
        for (int s=16; s; s>>=1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], s);
        if (!lane) y[row+r] = acc[r];
    }
}

#define VARIANT(B, C) \
    extern "C" __global__ void skip##B##_##C(const unsigned short *d, const unsigned *w, \
            const Quant *x, float *y) { down<B,C>(d,w,x,y); }
VARIANT(5,0) VARIANT(5,1) VARIANT(5,2) VARIANT(5,4)
VARIANT(6,0) VARIANT(6,1) VARIANT(6,2) VARIANT(6,4)
