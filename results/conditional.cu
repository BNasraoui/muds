// One-token FFN experiment, for the 8B gate/up matrix only.
#define HIDDEN 4096
#define FF 12288
#define HEADS 32
#define Q5 1
#include "../gpu/kernels.cu"
#include "../gpu/blocks.cuh"

constexpr int blocks = HIDDEN/32, plane = 2*FF*blocks;
constexpr int front_rows = FF+FF/2, front_plane = front_rows*blocks;

// The audit keeps a separate copy so the dense reference is always available.
// Copy complete rows, including Q4_K's plane of shared FP16 bases.
extern "C" __global__ void prepare(const unsigned short *d, const unsigned *w,
                                   unsigned short *dst, unsigned *out,
                                   const int *anchors, int bits) {
    int row = blockIdx.x, b = threadIdx.x;
    int src = (row < FF ? row : FF+anchors[row-FF])*blocks+b;
    int i = row*blocks+b;
    dst[i] = d[src];
    for (int j=0; j<bits; ++j) out[i+j*front_plane] = w[src+j*plane];
    if (bits==4 && b%8==0) out[4*front_plane+i/8] = w[4*plane+src/8];
}

// Precompute a Cauchy-Schwarz bound for each up row. In Q4_K the bias
// multiplies an integer group sum before subtraction; allow for that
// rounding separately, even if dequantization almost cancels the bias.
template<int Bits>
__device__ void row_bound(const unsigned short *d, const unsigned *w, float *bounds) {
    int row = blockIdx.x, b = threadIdx.x, i = (FF+row)*blocks+b;
    float scale, bias = 0;
    if (Bits == 4) affine(d, w, i, plane, scale, bias);
    else scale = from_half(d[i]);
    float ss = 0;
    for (int j=0; j<8; ++j) {
        unsigned a = (w[i+(j%4)*plane] >> (4*(j/4))) & 0x0f0f0f0fu;
        if (Bits == 5) a |= ((w[i+4*plane] >> j) & 0x01010101u)*0xf0u;
        for (int k=0; k<4; ++k) {
            float v = scale*(signed char)(a >> (8*k))-bias;
            float magnitude = fabsf(v) + 1e-6f*fabsf(bias);
            ss += magnitude*magnitude;
        }
    }
    float bound = 1.001f*sqrtf(reduce(ss)+1e-30f);
    if (!b) bounds[row] = bound;
}

// The input norm includes the actual quantized bytes and their scales.
__device__ void input_bound(const Quant *x, float *norm, int *count) {
    int b = threadIdx.x, ss = 0;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int a = x->words[j*stride+b];
        asm("dp4a.s32.s32 %0, %1, %1, %2;" : "=r"(ss) : "r"(a), "r"(ss));
    }
    float v = sqrtf(reduce((ss*x->scale[b])*x->scale[b])+1e-30f);
    if (!b) {
        *norm = v;
        *count = 0;
    }
}

// All 32 channels retain their original scale group. Each finished
// anchor gives a lower bound on its group's final peak. Uncertain rows
// go into a GPU queue; no estimates are substituted for their values.
extern "C" __global__ void certify(const float *bounds, const float *norm, const unsigned *mask,
                                    const float *front, float *ff, int *queue) {
    int j = blockIdx.x*blockDim.x+threadIdx.x, lane = j%32;
    unsigned flags = mask[j/32], lower = (1u<<lane)-1;
    bool done = (flags >> lane) & 1;
    float up = done ? front[FF+(j/32)*16+__popc(flags & lower)] : 0.f;
    float g = front[j], a = g/(1.f+expf(-g));
    float peak = warp_reduce<true>(fabsf(a*up));
    ff[j] = g;
    ff[FF+j] = up;
    float upper = fabsf(a)*(*norm*bounds[j]+1e-20f);
    bool zero = *norm < 1e8f && peak > 1e-12f && peak < 1e12f && upper < peak/256.f;
    unsigned live = __ballot_sync(0xffffffff, !done && !zero);
    int pos = 0;
    if (!lane && live) pos = atomicAdd(queue, __popc(live));
    pos = __shfl_sync(0xffffffff, pos, 0);
    if (!done && !zero) queue[1+pos+__popc(live & lower)] = j;
}

// Indexed counterpart of project8<Bits,2,1>. Adjacent lanes still read
// adjacent blocks of a row. Keep all integer dots and float reductions in
// production order. The queue starts with n. Pad an odd tail by repeating
// the last live row, never by loading a row that was certified zero.
template<int Bits>
__device__ void up_rows(const unsigned short *d, const unsigned *w, const Quant *x,
                        float *ff, const int *queue) {
    int first = (blockIdx.x*4 + threadIdx.x/32)*2, lane = threadIdx.x%32;
    int n = *queue;
    if (first >= n) return;
    int row[] = {queue[1+first], queue[1+min(first+1,n-1)]};
    float acc[2] = {};
    for (int b=lane; b<blocks; b+=32) {
        #pragma unroll
        for (int r=0; r<2; ++r) {
            int i = (FF+row[r])*blocks+b;
            float scale, bias;
            if (Bits == 4) affine(d,w,i,plane,scale,bias);
            else scale = from_half(d[i]);
            int dot = 0;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                unsigned a = (w[i+(j%4)*plane] >> (4*(j/4))) & 0x0f0f0f0fu;
                if (Bits == 5) a |= ((w[i+4*plane] >> j) & 0x01010101u)*0xf0u;
                asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot)
                    : "r"(a), "r"(x->words[j*stride+b]), "r"(dot));
            }
            if (Bits == 4) {
                float q = fmaf(float(dot),scale,-float(x->sum[b])*bias);
                acc[r] = fmaf(q,x->scale[b],acc[r]);
            } else {
                acc[r] = fmaf(float(dot),scale*x->scale[b],acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r=0; r<2; ++r) {
        float value = warp_reduce(acc[r]);
        if (!lane && first+r<n) ff[FF+row[r]] = value;
    }
}

#define VARIANT(B) \
    extern "C" __global__ void front##B(const unsigned short *d, const unsigned *w, \
            const Quant *x, float *y, float *norm, int *queue) { \
        if (blockIdx.x == front_rows/8) input_bound(x,norm,queue); \
        else project8<B,2,1>(d,w,x,y,blocks,front_rows,front_rows,1); \
    } \
    extern "C" __global__ void bound##B(const unsigned short *d, const unsigned *w, float *b) { \
        row_bound<B>(d,w,b); \
    } \
    extern "C" __global__ void up##B(const unsigned short *d, const unsigned *w, \
            const Quant *x, float *ff, const int *queue) { up_rows<B>(d,w,x,ff,queue); }
VARIANT(4)
VARIANT(5)
