// Pascal quantized inference. All reductions use the same order for prefill and
// decode. The build specializes dimensions for each supported checkpoint.
constexpr int stride = FF / 32;
constexpr int qkv_width = HEADS * 128 + 2048;
struct Quant {
    float scale[stride];
    int words[8 * stride];
#if Q5
    int sum[stride];
#endif
};
struct Choice { float value; int id; };

// Transpose 128 GGUF blocks at a time. Both formats store one half scale
// and 32 weights. Q5_0 has an additional high-bit mask before the nibbles.
extern "C" __global__ void unpack(const unsigned short *src, unsigned short *scales,
                                  unsigned *words, int plane) {
    constexpr int units = Q5 ? 11 : 17;
    __shared__ unsigned short tile[128 * units];
    int tid = threadIdx.x, index = blockIdx.x * 128 + tid;
    #pragma unroll
    for (int i = 0; i < units; ++i)
        tile[i*128+tid] = src[(blockIdx.x*units+i)*128+tid];
    __syncthreads();
    const unsigned short *block = tile + tid*units;
    scales[index] = block[0];
#if Q5
    // A zero high bit denotes a negative number. Transpose the sign mask
    // once so each byte holds the signs of one DP4A lane across all groups.
    unsigned neg = ~(block[1] | (unsigned(block[2]) << 16)), signs = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j)
        signs |= ((neg >> j) & 1u) << ((j%4)*8+j/4);
    words[index+4*plane] = signs;
    block += 2;
#endif
    #pragma unroll
    for (int j = 0; j < (Q5 ? 4 : 8); ++j)
        words[index+j*plane] = block[1+j*2] | (unsigned(block[2+j*2]) << 16);
}

__device__ __forceinline__ int weight_word(const int *w, int index, int plane, int j) {
#if Q5
    unsigned pair = w[index + (j%4)*plane];
    unsigned signs = w[index + 4*plane];
    unsigned lo = (pair >> ((j/4)*4)) & 0x0f0f0f0fu;
    return lo | (((signs >> j) & 0x01010101u) * 0xf0u);
#else
    return w[index + j*plane];
#endif
}

__device__ float from_half(unsigned short h) {
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(h));
    return result;
}

#if Q5
// Keep all six bits packed. One metadata word holds the FP16 base and the
// two signed 16-channel scale factors for this group.
extern "C" __global__ void unpack_q6(const unsigned char *src, unsigned *scales,
                                     unsigned *words, int plane) {
    int i = blockIdx.x * 128 + threadIdx.x;
    const unsigned char *block = src + (i/8)*210;
    int group = i % 8, quadrant = group % 4;
    scales[i] = block[208] | (block[209]<<8) | (block[192+group*2]<<16) |
                (unsigned(block[193+group*2])<<24);
    const unsigned char *low = block + (group/4)*64 + (quadrant%2)*32;
    const unsigned char *high = block + 128 + (group/4)*32;
    unsigned packed[6] = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int n = j*4+k;
            unsigned lo = (low[n] >> (quadrant/2*4)) & 15;
            unsigned hi = ((high[n] >> (quadrant*2)) & 3) ^ 2;
            packed[j%4] |= lo << (k*8+(j/4)*4);
            packed[4+j/4] |= hi << (k*8+(j%4)*2);
        }
    }
    for (int j = 0; j < 6; ++j) words[i+j*plane] = packed[j];
}

extern "C" __global__ void unpack_q4(const unsigned char *src, unsigned short *groups,
                                     unsigned *words, int plane, unsigned *bases) {
    int i = blockIdx.x*128 + threadIdx.x;
    const unsigned char *block = src + (i/8)*144;
    int g = i%8;
    if (!g) bases[i/8] = block[0] | (block[1]<<8) | (block[2]<<16) | (unsigned(block[3])<<24);
    const unsigned char *s = block+4;
    int d = g < 4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    int m = g < 4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
    groups[i] = d | (m<<8);
    const unsigned char *p = block+16+(g/2)*32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned word = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned lo = (p[j*4+k] >> ((g%2)*4)) & 15;
            unsigned hi = (p[j*4+k+16] >> ((g%2)*4)) & 15;
            word |= (lo | (hi<<4)) << (k*8);
        }
        words[i+j*plane] = word;
    }
}

__device__ void affine(const unsigned short *s, const unsigned *w, int i, int plane,
                       float &scale, float &bias) {
    unsigned base = w[4*plane+i/8], factors = s[i];
    scale = from_half(base & 65535) * (factors & 255);
    bias = from_half(base >> 16) * (factors >> 8);
}
extern "C" __global__ void embed_q4(const int *state, const unsigned short *s, const unsigned *w,
                                     float *x) {
    int t = blockIdx.y, col = blockIdx.x*256 + threadIdx.x;
    int i = state[1+t]*(HIDDEN/32) + col/32;
    constexpr int plane = 151936*(HIDDEN/32);
    float scale, bias;
    affine(s, w, i, plane, scale, bias);
    unsigned q = (w[i+(col%16/4)*plane] >> ((col%4)*8+(col%32/16)*4)) & 15;
    x[t*HIDDEN+col] = scale*q - bias;
}
#endif

template<bool Max = false>
__device__ float warp_reduce(float v) {
    for (int s = 16; s; s >>= 1) {
        float v2 = __shfl_xor_sync(0xffffffff, v, s);
        v = Max ? fmaxf(v, v2) : v + v2;
    }
    return v;
}
template<bool Max = false>
__device__ float reduce(float v) {
    __shared__ float partial[32];
    int lane = threadIdx.x % 32;
    v = warp_reduce<Max>(v);
    __syncthreads();
    if (!lane) partial[threadIdx.x / 32] = v;
    __syncthreads();
    return warp_reduce<Max>(lane < blockDim.x/32 ? partial[lane] : (Max ? -3.4028234e38f : 0.f));
}

// A warp packs one Q8_0 block. Store each group of four bytes in its own
// plane, so a projection warp can read 32 adjacent blocks in one transaction.
__device__ void pack(Quant *out, int col, float v) {
    int b = col >> 5, lane = col & 31;
    float peak = warp_reduce<true>(fabsf(v));
    // Preserve the original 16-head rounding order. The wider models use
    // the direct multiplier from GGML's AVX2 activation quantizer.
    float scale = peak / 127.f;
    if (!lane) out->scale[b] = scale;
    float inv = HEADS == 16 ? (scale ? 1.f / scale : 0.f) : (peak ? 127.f / peak : 0.f);
    int value = __float2int_rn(v * inv);
#if Q5
    // Sum the quantized activation once for the Q4_K minimum correction.
    float sum = warp_reduce(float(value));
    if (!lane) out->sum[b] = int(sum);
#endif
    unsigned word = value & 255;
    word |= __shfl_down_sync(0xffffffff, word, 1) << 8;
    word |= __shfl_down_sync(0xffffffff, word, 2) << 16;
    if (!(lane & 3)) out->words[(lane / 4) * stride + b] = word;
}

extern "C" __global__ void embed(const int *state, const unsigned short *d, const int *w,
                                  float *x) {
    int t = blockIdx.y, col = blockIdx.x*256 + threadIdx.x;
    int index = state[1+t]*(HIDDEN/32) + col/32;
    int word = weight_word(w, index, 151936*(HIDDEN/32), col%32/4);
    x[t*HIDDEN+col] = from_half(d[index]) * (signed char)(word >> (8*(col&3)));
}

extern "C" __global__ void rms(float *x, const float *residual, const float *weight,
                                Quant *out, int first) {
    int t = first + blockIdx.x;
    int j = threadIdx.x;
    float v[HIDDEN/256], ss = 0;
    #pragma unroll
    for (int i = 0; i < HIDDEN/256; ++i) {
        int idx = t*HIDDEN + j + i*256;
        v[i] = x[idx] + (residual ? residual[blockIdx.x*HIDDEN + j + i*256] : 0.f);
        x[idx] = v[i];
        ss += v[i]*v[i];
    }
    float inv = rsqrtf(reduce(ss)/float(HIDDEN) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < HIDDEN/256; ++i) {
        int col = j + i*256;
        pack(out + blockIdx.x, col, v[i]*inv*weight[col]);
    }
}

template<int Tile>
__device__ void matvec(const unsigned short *d, const int *w, const Quant *x, float *y,
                       int blocks, int rows, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int first = blockIdx.y * Tile;
    float acc[Tile] = {};
    for (int b = lane; b < blocks; b += 32) {
        int index = row * blocks + b;
        float scale = from_half(d[index]);
        int a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = weight_word(w, index, rows*blocks, j);
        #pragma unroll
        for (int i = 0; i < Tile; ++i) {
            // Buffers have 64 slots. A partial tile can read the padding;
            // only the live rows are stored and used by subsequent kernels.
            const Quant &token = x[first+i];
            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot)
                    : "r"(a[j]), "r"(token.words[b+j*stride]), "r"(dot));
            acc[i] += float(dot) * (scale*token.scale[b]);
        }
    }
    #pragma unroll
    for (int i = 0; i < Tile; ++i) {
        float sum = warp_reduce(acc[i]);
        if (!lane && first+i < n) y[(first+i)*rows + row] = sum;
    }
}
#define MATMUL(name, tile) \
    extern "C" __global__ void name(const unsigned short *d, const int *w, const Quant *x, \
                                    float *y, int blocks, int rows, int n) { \
        matvec<tile>(d, w, x, y, blocks, rows, n); \
    }
MATMUL(single, 1)
#if HIDDEN == 1024
MATMUL(dual, 2)
#endif
MATMUL(tiled, 8)

// Process two output rows in each warp so every activation load feeds
// both dot products. Keep the lane assignment and reduction order of single.
extern "C" __global__ void paired(const unsigned short *d, const int *w, const Quant *x,
                                  float *y, int blocks, int rows, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 2;
    int lane = threadIdx.x % 32;
    int first = blockIdx.y * 16;
    float acc[16][2] = {};
    for (int b = lane; b < blocks; b += 32) {
        int index = row * blocks + b;
        float s0 = from_half(d[index]), s1 = from_half(d[index+blocks]);
        int a[8], c[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            a[j] = weight_word(w, index, rows*blocks, j);
            c[j] = weight_word(w, index + blocks, rows*blocks, j);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const Quant &token = x[first+i];
            int dot0 = 0, dot1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int v = token.words[b+j*stride];
                asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot0) : "r"(a[j]), "r"(v), "r"(dot0));
                asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot1) : "r"(c[j]), "r"(v), "r"(dot1));
            }
            acc[i][0] += float(dot0) * (s0*token.scale[b]);
            acc[i][1] += float(dot1) * (s1*token.scale[b]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float sum0 = warp_reduce(acc[i][0]), sum1 = warp_reduce(acc[i][1]);
        if (!lane && first+i < n) {
            y[(first+i)*rows + row] = sum0;
            y[(first+i)*rows + row+1] = sum1;
        }
    }
}

// One block per head. Q and K undergo head RMSNorm and split-half RoPE.
// KV is head-major; the head stride must match the allocated context.
template<int Capacity>
__device__ __forceinline__ void rotate_at(const int *state, float *qkv, const float *norm,
                                         const float *phase, float *keys, float *values) {
    int t = blockIdx.y, h = blockIdx.x, j = threadIdx.x;
    int p = state[0] + t;
    float *head = qkv + t*qkv_width + h*128;
    float a = head[j], b = head[j+64];
    float inv = rsqrtf(reduce(a*a+b*b)/128.f + 1e-6f);
    norm += h >= HEADS ? 128 : 0;
    a *= inv * norm[j];
    b *= inv * norm[j+64];
    float cs = phase[p*128+j*2], sn = phase[p*128+j*2+1];
    float *dst = head;
    if (h >= HEADS) {
        int base = ((h-HEADS)*Capacity+p)*128;
        dst = keys + base;
        values[base+j] = head[1024+j];
        values[base+j+64] = head[1024+j+64];
    }
    dst[j] = a*cs - b*sn;
    dst[j+64] = a*sn + b*cs;
}

// Each warp handles every eighth position. Keep scores and the eight
// partial value vectors local, and emit quantized input for the next matmul.
template<int Capacity>
__device__ __forceinline__ void attend_at(const int *state, const float *qkv,
                                          const float *keys, const float *values, Quant *out, int first) {
    __shared__ float score[Capacity], partial[8][128];
    int t = first + blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    int warp = tid / 32, lane = tid % 32;
    int count = state[0] + t + 1;
    const float *q = qkv + t*qkv_width + h*128;
    keys += h/(HEADS/8) * Capacity*128;
    values += h/(HEADS/8) * Capacity*128;
    float peak = -3.4028234e38f;
    for (int p = warp; p < count; p += 8) {
        float dot = 0;
        #pragma unroll
        for (int j = lane; j < 128; j += 32) dot += q[j] * keys[p*128+j];
        float s = warp_reduce(dot)*0.08838834764831845f;
        peak = fmaxf(s, peak);
        if (!lane) score[p] = s;
    }
    peak = reduce<true>(peak);
    float sum = 0;
    for (int p = tid; p < count; p += 256) {
        score[p] = expf(score[p] - peak);
        sum += score[p];
    }
    float inv = 1.f/reduce(sum);
    float acc[4] = {};
    for (int p = warp; p < count; p += 8) {
        float w = score[p]*inv;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += w*values[p*128 + j*32 + lane];
    }
    for (int j = 0; j < 4; ++j) partial[warp][j*32+lane] = acc[j];
    __syncthreads();
    if (tid < 128) {
        float value = 0;
        for (int w = 0; w < 8; ++w) value += partial[w][tid];
        pack(out+blockIdx.y, h*128+tid, value);
    }
}

#define KV_KERNELS(SUFFIX, CAPACITY) \
extern "C" __global__ void rotate##SUFFIX(const int *state, float *qkv, const float *norm, \
                                         const float *phase, float *keys, float *values) { \
    rotate_at<CAPACITY>(state, qkv, norm, phase, keys, values); \
} \
extern "C" __global__ void attention##SUFFIX(const int *state, const float *qkv, \
        const float *keys, const float *values, Quant *out, int first) { \
    attend_at<CAPACITY>(state, qkv, keys, values, out, first); \
}
KV_KERNELS(, 1024)
KV_KERNELS(_long, 2048)
#undef KV_KERNELS

extern "C" __global__ void swiglu(const float *ff, Quant *out) {
    int t = blockIdx.y, j = blockIdx.x*256 + threadIdx.x;
    ff += t*(2*FF);
    float g = ff[j];
    pack(out+t, j, g/(1.f+expf(-g))*ff[j+FF]);
}

__device__ Choice best(Choice a, Choice b) {
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
__device__ Choice block_best(Choice x) {
    __shared__ Choice shared[256];
    int i = threadIdx.x;
    shared[i] = x;
    for (int step = 128; step; step /= 2) {
        __syncthreads();
        if (i < step) shared[i] = best(shared[i], shared[i+step]);
    }
    return i == 0 ? shared[0] : x;
}
extern "C" __global__ void shortlist(const float *logits, Choice *choices) {
    int id = blockIdx.x*256 + threadIdx.x;
    logits += blockIdx.y*151936;
    choices += blockIdx.y*((151936+255)/256);
    Choice c = block_best({id < 151936 ? logits[id] : -3.4028234e38f, id});
    if (!threadIdx.x) choices[blockIdx.x] = c;
}
extern "C" __global__ void select_token(const Choice *choices, int *state, int n,
                                        const float *draft_logits) {
    choices += blockIdx.y*((151936+255)/256);
    Choice c = choices[threadIdx.x];
    for (int i = threadIdx.x+256; i < (151936+255)/256; i += 256) c = best(c, choices[i]);
    c = block_best(c);
#if HIDDEN == 1024
    if (draft_logits) {
        // Only the winning shortlist block can hide the runner-up. Revisit
        // that block and combine it with the remaining block winners.
        __shared__ Choice winner;
        if (!threadIdx.x) winner = c;
        __syncthreads();
        int id = (winner.id / 256)*256 + threadIdx.x;
        float second = id < 151936 && id != winner.id ? draft_logits[id] : -3.4028234e38f;
        for (int i = threadIdx.x; i < (151936+255)/256; i += 256)
            if (choices[i].id != winner.id) second = fmaxf(second, choices[i].value);
        float gap = winner.value - reduce<true>(second);
        if (!threadIdx.x) state[2] = __float_as_int(gap);
    }
#endif
    if (!threadIdx.x) {
        if (!blockIdx.y) state[0] += n;
        state[1+blockIdx.y] = c.id;
    }
}
