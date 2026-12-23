// Screen a gate/up pair before loading either complete row.
#define HIDDEN 4096
#define FF 12288
#define HEADS 32
#define Q5 1
#include "../gpu/kernels.cu"
#include "../gpu/blocks.cuh"

constexpr int blocks = HIDDEN/32, plane = 2*FF*blocks, half_rows = FF/2;
struct Plan {
    int anchor[half_rows], candidate[half_rows];
    int rank[HIDDEN], col[64], keep[8][blocks];
};
struct Input {
    float norm, residual, selected[64];
};
struct Bound {
    float4 radius[half_rows]; // residual and roundoff coefficients, gate then up
    float2 part[64][half_rows];
};

// Load-time copies only. Keep the 16 anchors per group in original order
// and preserve all rows' original block scales and Q4_K corrections.
extern "C" __global__ void prepare(const unsigned short *d, const unsigned *w,
                                   unsigned short *dst, unsigned *out,
                                   const Plan *plan, int bits) {
    int r = blockIdx.x, b = threadIdx.x;
    int src = (plan->anchor[r%half_rows]+(r/half_rows)*FF)*blocks+b;
    int i = r*blocks+b;
    dst[i] = d[src];
    for (int j=0; j<bits; ++j) out[i+j*(plane/2)] = w[src+j*plane];
    if (bits==4 && b%8==0) out[2*plane+i/8] = w[4*plane+src/8];
}

template<int Bits>
__device__ void prepare_bounds(const unsigned short *d, const unsigned *w, Bound *bounds,
                               const Plan *plan) {
    int r = blockIdx.x, b = threadIdx.x;
    float radius[4];
    #pragma unroll
    for (int h=0; h<2; ++h) {
        int i = (plan->candidate[r]+h*FF)*blocks+b;
        float scale, bias = 0;
        if (Bits==4) affine(d,w,i,plane,scale,bias);
        else scale = from_half(d[i]);
        float total = 0, tail = 0;
        for (int j=0; j<8; ++j) {
            unsigned a = (w[i+(j%4)*plane] >> (4*(j/4))) & 0x0f0f0f0fu;
            if (Bits==5) a |= ((w[i+4*plane] >> j) & 0x01010101u)*0xf0u;
            for (int k=0; k<4; ++k) {
                float value = scale*(signed char)(a >> (8*k))-bias;
                int rank = plan->rank[32*b+j*4+k];
                total += value*value;
                if (rank<0) tail += value*value;
                else if (h==0) bounds->part[rank][r].x = value;
                else bounds->part[rank][r].y = value;
            }
        }
        // Bound the FP32 partial-dot and dense reduction errors separately
        // from the tail. Q4's rounded sum*bias can survive cancellation.
        radius[2*h] = 1.001f*sqrtf(reduce(tail)+1e-30f);
        radius[2*h+1] = 1e-4f*sqrtf(reduce(total)+1e-30f)
                       +1e-6f*sqrtf(reduce(32*bias*bias)+1e-30f);
    }
    if (!b) bounds->radius[r] = make_float4(radius[0],radius[1],radius[2],radius[3]);
}

__device__ void get_input(const Quant *x, Input *input, int *queue, const Plan *plan, int width) {
    int b = threadIdx.x, sum = 0, tail = 0;
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int a = x->words[j*stride+b], t = a & plan->keep[j][b];
        asm("dp4a.s32.s32 %0, %1, %1, %2;" : "=r"(sum) : "r"(a), "r"(sum));
        asm("dp4a.s32.s32 %0, %1, %1, %2;" : "=r"(tail) : "r"(t), "r"(tail));
    }
    float s = x->scale[b];
    float full = sqrtf(reduce((sum*s)*s)+1e-30f);
    float rest = sqrtf(reduce((tail*s)*s)+1e-30f);
    if (!b) {
        input->norm = full;
        input->residual = rest;
        *queue = 0;
    }
    if (b<width) {
        int c = plan->col[b], word = x->words[(c%32/4)*stride+c/32];
        input->selected[b] = x->scale[c/32]*(signed char)(word >> (8*(c%4)));
    }
}

template<int K>
__device__ void screen(const Bound *bounds, const Input *input, const Plan *plan,
                       const float *front, float *ff, int *queue) {
    int r = blockIdx.x*blockDim.x+threadIdx.x, lane = threadIdx.x%32;
    int a = plan->anchor[r], c = plan->candidate[r];
    float gate = front[r], up = front[r+half_rows];
    ff[a] = gate;
    ff[FF+a] = up;
    ff[c] = ff[FF+c] = 0;
    float peak = fabsf(gate/(1.f+expf(-gate))*up);
    for (int s=8; s; s>>=1) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,s));
    float g = 0, u = 0;
    #pragma unroll 8
    for (int k=0; k<K; ++k) {
        float2 w = bounds->part[k][r];
        float x = input->selected[k];
        g = fmaf(x,w.x,g);
        u = fmaf(x,w.y,u);
    }
    float4 b = bounds->radius[r];
    float dg = b.x*input->residual + b.y*input->norm + 1e-20f;
    float du = b.z*input->residual + b.w*input->norm + 1e-20f;
    float hi = g + dg;
    // For g <= -2, |SiLU(g)| <= -g*exp(g), increasing up to -2.
    // Else cover the interior negative extremum as well as positive g.
    float silu = hi < -2 ? -hi*expf(fmaxf(-80.f,hi)) : fmaxf(.279f,hi);
    float upper = fminf(silu,fabsf(g)+dg)*(fabsf(u)+du);
    bool zero = input->norm < 1e8f && peak > 1e-12f && peak < 1e12f && upper < peak/256.f;
    unsigned live = __ballot_sync(0xffffffff,!zero);
    int pos = 0;
    if (!lane && live) pos = atomicAdd(queue,__popc(live));
    pos = __shfl_sync(0xffffffff,pos,0);
    if (!zero) queue[1+pos+__popc(live & ((1u<<lane)-1))] = c;
}

// One warp per unresolved pair. Recompute the complete dots in production
// order; the partial sums above are never used as inference results.
template<int Bits>
__device__ void fallback(const unsigned short *d, const unsigned *w, const Quant *x,
                         float *ff, const int *queue) {
    int idx = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x%32;
    if (idx >= *queue) return;
    int row = queue[1+idx];
    float acc[2] = {};
    for (int b=lane; b<blocks; b+=32) {
        #pragma unroll
        for (int h=0; h<2; ++h) {
            int i = (row+h*FF)*blocks+b;
            float scale, bias;
            if (Bits==4) affine(d,w,i,plane,scale,bias);
            else scale = from_half(d[i]);
            int dot = 0;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                unsigned v = (w[i+(j%4)*plane] >> (4*(j/4))) & 0x0f0f0f0fu;
                if (Bits==5) v |= ((w[i+4*plane] >> j) & 0x01010101u)*0xf0u;
                asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot)
                    : "r"(v), "r"(x->words[j*stride+b]), "r"(dot));
            }
            if (Bits==4) {
                float q = fmaf(float(dot),scale,-float(x->sum[b])*bias);
                acc[h] = fmaf(q,x->scale[b],acc[h]);
            } else acc[h] = fmaf(float(dot),scale*x->scale[b],acc[h]);
        }
    }
    #pragma unroll
    for (int h=0; h<2; ++h) {
        float v = warp_reduce(acc[h]);
        if (!lane) ff[row+h*FF] = v;
    }
}

#define VARIANT(B) \
    extern "C" __global__ void front##B(const unsigned short *d, const unsigned *w, \
            const Quant *x, float *y, Input *norm, int *queue, const Plan *p, int width) { \
        if (blockIdx.x == FF/8) get_input(x,norm,queue,p,width); \
        else project8<B,2,1>(d,w,x,y,blocks,FF,FF,1); \
    } \
    extern "C" __global__ void bound##B(const unsigned short *d, const unsigned *w, \
            Bound *b, const Plan *p) { prepare_bounds<B>(d,w,b,p); } \
    extern "C" __global__ void up##B(const unsigned short *d, const unsigned *w, \
            const Quant *x, float *ff, const int *q) { fallback<B>(d,w,x,ff,q); }
VARIANT(4)
VARIANT(5)
#define SCREEN(K) \
    extern "C" __global__ void certify##K(const Bound *b, const Input *x, const Plan *p, \
            const float *front, float *y, int *q) { screen<K>(b,x,p,front,y,q); }
SCREEN(32)
SCREEN(64)
