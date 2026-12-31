#pragma once
// Compact all-Q4 GPU DFlash block-diffusion drafter for Qwen3-30B-A3B-Instruct-2507
// Target: RedHatAI/Qwen3-30B-A3B-Instruct-2507-speculator.dflash (5 layers, d=2048, ff=6144, block=8, 32K head)
// Total VRAM: ~198.6 MiB weights + 20 MiB FP16 KV cache + ~8 MiB scratch = ~227 MiB.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace dflash {

constexpr int D_MODEL = 2048;
constexpr int D_FF = 6144;
constexpr int N_LAYERS = 5;
constexpr int N_HEADS = 32;
constexpr int N_KV_HEADS = 4;
constexpr int HEAD_DIM = 128;
constexpr int D_Q = N_HEADS * HEAD_DIM;      // 4096
constexpr int D_KV = N_KV_HEADS * HEAD_DIM;  // 512
constexpr int D_QKV = D_Q + 2 * D_KV;        // 5120
constexpr int DRAFT_VOCAB = 32000;
constexpr int TARGET_VOCAB = 151936;
constexpr int MAX_CTX = 2048;
constexpr int BLOCK_SIZE = 8;
constexpr int MAX_INGEST = 128;

struct alignas(16) Q8Block {
    int4 q0;      // elements 0..15 (16 int8)
    int4 q1;      // elements 16..31 (16 int8)
    float d;      // scale = amax / 127.0f
    float pad[3];
};
static_assert(sizeof(Q8Block) == 48);

struct Q4Mat {
    __half *scales = nullptr; // [rows * (cols/32)]
    int4 *packed = nullptr;   // [rows * (cols/32)] (16 bytes per 32 weights)
    int rows = 0;
    int blocks = 0;           // cols / 32
};

inline void df_check(cudaError_t s, const char *where) {
    if (s != cudaSuccess) {
        std::fprintf(stderr, "DFlash CUDA error at %s: %s\n", where, cudaGetErrorString(s));
        std::_Exit(EXIT_FAILURE);
    }
}

__global__ void df_init_block_emb(const unsigned short *__restrict__ anchor_bf16,
                                  const float *__restrict__ mask_emb,
                                  float *__restrict__ h_out, int B) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= D_MODEL) return;
    int t = blockIdx.y;
    if (t == 0) {
        unsigned u = unsigned(anchor_bf16[c]) << 16;
        h_out[c] = __uint_as_float(u);
    } else if (t < B) {
        h_out[t * D_MODEL + c] = mask_emb[c];
    }
}

// Concatenate 5 captured FP32 hidden state buffers [row_off .. row_off+n-1, 2048] -> Q8Block[n, 320]
__global__ void df_cat_q8(const float *__restrict__ hs0, const float *__restrict__ hs1,
                          const float *__restrict__ hs2, const float *__restrict__ hs3,
                          const float *__restrict__ hs4, Q8Block *__restrict__ dst, int row_off) {
    int row = blockIdx.y;
    int blk = blockIdx.x; // 0..319
    int lane = threadIdx.x;
    int s = blk / 64;
    int off = (row + row_off) * D_MODEL + (blk % 64) * 32 + lane;
    const float *src = s == 0 ? hs0 : s == 1 ? hs1 : s == 2 ? hs2 : s == 3 ? hs3 : hs4;
    float v = src[off];
    float amax = fabsf(v);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    float scale = amax / 127.0f;
    signed char q = amax == 0.0f ? 0 : static_cast<signed char>(rintf(v / scale));
    Q8Block &out = dst[row * 320 + blk];
    reinterpret_cast<signed char *>(&out.q0)[lane] = q;
    if (!lane) out.d = scale;
}

// RMSNorm on [n, 2048] -> Q8Block[n, 64] (no residual write)
__global__ void df_rms_q8(const float *__restrict__ x, const float *__restrict__ weight,
                          Q8Block *__restrict__ dst) {
    __shared__ float s_sum[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float *xr = x + row * D_MODEL;
    float ss = 0.0f;
    float vals[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int c = k * 256 + tid;
        float v = xr[c];
        vals[k] = v;
        ss += v * v;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < 8 ? s_sum[tid] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) t += __shfl_xor_sync(0xffffffff, t, d);
        if (!tid) s_sum[0] = rsqrtf(t / float(D_MODEL) + 1e-6f);
    }
    __syncthreads();
    float inv = s_sum[0];
    int warp = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int blk = k * 8 + warp;
        int c = blk * 32 + lane;
        float v = vals[k] * inv * weight[c];
        float amax = fabsf(v);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
        float sc = amax / 127.0f;
        signed char q = amax == 0.0f ? 0 : static_cast<signed char>(rintf(v / sc));
        Q8Block &out = dst[row * 64 + blk];
        reinterpret_cast<signed char *>(&out.q0)[lane] = q;
        if (!lane) out.d = sc;
    }
}

// SwiGLU on [n, 12288] (gate in [0..6143], up in [6144..12287]) -> Q8Block[n, 192]
__global__ void df_swiglu_q8(const float *__restrict__ gu, Q8Block *__restrict__ dst) {
    int row = blockIdx.y;
    int blk = blockIdx.x; // 0..191
    int lane = threadIdx.x;
    int col = blk * 32 + lane;
    const float *base = gu + row * (2 * D_FF);
    float g = base[col];
    float u = base[D_FF + col];
    float v = (g / (1.0f + expf(-g))) * u;
    float amax = fabsf(v);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    float sc = amax / 127.0f;
    signed char q = amax == 0.0f ? 0 : static_cast<signed char>(rintf(v / sc));
    Q8Block &out = dst[row * 192 + blk];
    reinterpret_cast<signed char *>(&out.q0)[lane] = q;
    if (!lane) out.d = sc;
}

// Q4 DP4A GEMM with shared-memory activation staging (32 blocks/tile) and R rows/warp.
// 128 threads = 4 warps -> 4*R output rows per CTA.
template<int T, int R, bool ADD_RES>
__global__ void df_q4_gemm(const __half *__restrict__ scales, const int4 *__restrict__ packed,
                           const Q8Block *__restrict__ x, float *__restrict__ y,
                           int rows, int blocks, int n, int row_offset, int y_pitch) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = (blockIdx.x * 4 + warp) * R;
    int t0 = blockIdx.y * T;
    int m = n - t0 < T ? n - t0 : T;
    __shared__ int4 sq0[T][32];
    __shared__ int4 sq1[T][32];
    __shared__ float sd[T][32];
    float acc[R][T]{};
    #pragma unroll 1
    for (int b0 = 0; b0 < blocks; b0 += 32) {
        for (int idx = threadIdx.x; idx < m * 32; idx += 128) {
            int t = idx >> 5, k = idx & 31;
            const Q8Block &xb = x[(t0 + t) * blocks + b0 + k];
            sq0[t][k] = xb.q0;
            sq1[t][k] = xb.q1;
            sd[t][k] = xb.d;
        }
        __syncthreads();
        int b = b0 + lane;
        if (b < blocks) {
            #pragma unroll
            for (int r = 0; r < R; r++) {
                int row = base_row + r;
                if (row < rows) {
                    size_t widx = size_t(row + row_offset) * blocks + b;
                    int4 v = packed[widx];
                    float ws = __half2float(scales[widx]) * 0.0625f;
                    int lo0 = int((unsigned(v.x) << 4) & 0xf0f0f0f0u);
                    int lo1 = int((unsigned(v.y) << 4) & 0xf0f0f0f0u);
                    int lo2 = int((unsigned(v.z) << 4) & 0xf0f0f0f0u);
                    int lo3 = int((unsigned(v.w) << 4) & 0xf0f0f0f0u);
                    int hi0 = int(unsigned(v.x) & 0xf0f0f0f0u);
                    int hi1 = int(unsigned(v.y) & 0xf0f0f0f0u);
                    int hi2 = int(unsigned(v.z) & 0xf0f0f0f0u);
                    int hi3 = int(unsigned(v.w) & 0xf0f0f0f0u);
                    #pragma unroll
                    for (int t = 0; t < T; t++) {
                        if (t < m) {
                            int4 x0 = sq0[t][lane];
                            int4 x1 = sq1[t][lane];
                            int dot = __dp4a(lo0, x0.x, 0);
                            dot = __dp4a(lo1, x0.y, dot);
                            dot = __dp4a(lo2, x0.z, dot);
                            dot = __dp4a(lo3, x0.w, dot);
                            dot = __dp4a(hi0, x1.x, dot);
                            dot = __dp4a(hi1, x1.y, dot);
                            dot = __dp4a(hi2, x1.z, dot);
                            dot = __dp4a(hi3, x1.w, dot);
                            acc[r][t] = __fmaf_rn(float(dot), ws * sd[t][lane], acc[r][t]);
                        }
                    }
                }
            }
        }
        if (b0 + 32 < blocks) __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        int row = base_row + r;
        if (row < rows) {
            #pragma unroll
            for (int t = 0; t < T; t++) {
                if (t < m) {
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) acc[r][t] += __shfl_xor_sync(0xffffffff, acc[r][t], d);
                    if (!lane) {
                        float &dst = y[(t0 + t) * y_pitch + row];
                        if constexpr (ADD_RES) dst += acc[r][t];
                        else dst = acc[r][t];
                    }
                }
            }
        }
    }
}

template<bool ADD_RES = false>
inline void launch_q4(const Q4Mat &w, const Q8Block *x, float *y, int n,
                      cudaStream_t st, int row_offset = 0, int rows_override = 0, int y_pitch = 0) {
    int rows = rows_override ? rows_override : w.rows;
    int pitch = y_pitch ? y_pitch : rows;
    if (n <= 4) {
        df_q4_gemm<4, 2, ADD_RES><<<dim3((rows + 7) / 8, 1), 128, 0, st>>>(
            w.scales, w.packed, x, y, rows, w.blocks, n, row_offset, pitch);
    } else if (rows >= 8192) {
        df_q4_gemm<8, 2, ADD_RES><<<dim3((rows + 7) / 8, (n + 7) / 8), 128, 0, st>>>(
            w.scales, w.packed, x, y, rows, w.blocks, n, row_offset, pitch);
    } else {
        df_q4_gemm<8, 1, ADD_RES><<<dim3((rows + 3) / 4, (n + 7) / 8), 128, 0, st>>>(
            w.scales, w.packed, x, y, rows, w.blocks, n, row_offset, pitch);
    }
}

// Context K/V norm + NeoX RoPE -> store FP16 into KV cache [pos_start .. pos_start + n - 1]
// Input kv_in: [n, 1024] where [0..511]=K, [512..1023]=V
__global__ void df_ctx_kv_store(const float *__restrict__ kv_in, const float *__restrict__ k_norm,
                                __half *__restrict__ k_cache, __half *__restrict__ v_cache,
                                int pos_start) {
    int t = blockIdx.y;
    int h = blockIdx.x; // 0..3
    int d = threadIdx.x; // 0..63 (handles pair d and d+64)
    const float *kr = kv_in + t * (2 * D_KV) + h * HEAD_DIM;
    const float *vr = kv_in + t * (2 * D_KV) + D_KV + h * HEAD_DIM;
    float x0 = kr[d], x1 = kr[d + 64];
    float ss = x0 * x0 + x1 * x1;
    __shared__ float s_part[2];
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, s);
    if ((d & 31) == 0) s_part[d >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((s_part[0] + s_part[1]) / float(HEAD_DIM) + 1e-6f);
    float n0 = x0 * inv * k_norm[d];
    float n1 = x1 * inv * k_norm[d + 64];
    float pos = float(pos_start + t);
    float inv_freq = powf(1e7f, -float(2 * d) / float(HEAD_DIM));
    float ang = pos * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    int out_idx = (pos_start + t) * D_KV + h * HEAD_DIM;
    k_cache[out_idx + d] = __float2half(n0 * cs - n1 * sn);
    k_cache[out_idx + d + 64] = __float2half(n1 * cs + n0 * sn);
    v_cache[out_idx + d] = __float2half(vr[d]);
    v_cache[out_idx + d + 64] = __float2half(vr[d + 64]);
}

// Block Q/K norm + NeoX RoPE in-place on qkv [B, 5120] and store K/V into cache at [pos_start .. pos_start + B - 1]
__global__ void df_blk_qkv_rope(float *__restrict__ qkv, const float *__restrict__ q_norm,
                                const float *__restrict__ k_norm,
                                __half *__restrict__ k_cache, __half *__restrict__ v_cache,
                                int pos_start) {
    int t = blockIdx.y;
    int idx = blockIdx.x; // 0..31 = Q heads, 32..35 = K/V heads
    int d = threadIdx.x;  // 0..63
    float *row = qkv + t * D_QKV;
    float pos = float(pos_start + t);
    float inv_freq = powf(1e7f, -float(2 * d) / float(HEAD_DIM));
    float ang = pos * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    __shared__ float s_part[2];
    if (idx < N_HEADS) {
        float *qr = row + idx * HEAD_DIM;
        float x0 = qr[d], x1 = qr[d + 64];
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, s);
        if ((d & 31) == 0) s_part[d >> 5] = ss;
        __syncthreads();
        float inv = rsqrtf((s_part[0] + s_part[1]) / float(HEAD_DIM) + 1e-6f);
        float n0 = x0 * inv * q_norm[d];
        float n1 = x1 * inv * q_norm[d + 64];
        qr[d] = n0 * cs - n1 * sn;
        qr[d + 64] = n1 * cs + n0 * sn;
    } else {
        int h = idx - N_HEADS;
        float *kr = row + D_Q + h * HEAD_DIM;
        float *vr = row + D_Q + D_KV + h * HEAD_DIM;
        float x0 = kr[d], x1 = kr[d + 64];
        float ss = x0 * x0 + x1 * x1;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, s);
        if ((d & 31) == 0) s_part[d >> 5] = ss;
        __syncthreads();
        float inv = rsqrtf((s_part[0] + s_part[1]) / float(HEAD_DIM) + 1e-6f);
        float n0 = x0 * inv * k_norm[d];
        float n1 = x1 * inv * k_norm[d + 64];
        int out_idx = (pos_start + t) * D_KV + h * HEAD_DIM;
        k_cache[out_idx + d] = __float2half(n0 * cs - n1 * sn);
        k_cache[out_idx + d + 64] = __float2half(n1 * cs + n0 * sn);
        v_cache[out_idx + d] = __float2half(vr[d]);
        v_cache[out_idx + d + 64] = __float2half(vr[d + 64]);
    }
}

// Causal GQA attention for block [B] attending to [0 .. ctx_len + t], outputting Q8Block[B, 128] for o_proj!
__global__ void df_causal_attn_q8(const float *__restrict__ qkv,
                                  const __half *__restrict__ k_cache,
                                  const __half *__restrict__ v_cache,
                                  Q8Block *__restrict__ o_in_q8,
                                  int ctx_len) {
    int h = blockIdx.x;   // 0..31
    int t = blockIdx.y;   // 0..B-1
    int d = threadIdx.x;  // 0..127
    int kv_h = h >> 3;
    float qv = qkv[t * D_QKV + h * HEAD_DIM + d] * 0.08838834764831845f; // 1 / sqrt(128)
    __shared__ float s_dot[4];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;
    int total_k = ctx_len + t + 1;
    for (int p = 0; p < total_k; p++) {
        int off = p * D_KV + kv_h * HEAD_DIM + d;
        float prod = qv * __half2float(k_cache[off]);
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, s);
        if ((d & 31) == 0) s_dot[d >> 5] = prod;
        __syncthreads();
        float score = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        acc = acc * alpha + beta * __half2float(v_cache[off]);
        m_i = m_new;
        __syncthreads();
    }
    float out_v = acc / l_i;
    // Quantize 128 elements (4 warps = 4 blocks of 32) directly into o_in_q8[t * 128 + h * 4 + warp]
    float amax = fabsf(out_v);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, s));
    float sc = amax / 127.0f;
    signed char q = amax == 0.0f ? 0 : static_cast<signed char>(rintf(out_v / sc));
    int blk = h * 4 + (d >> 5);
    int lane = d & 31;
    Q8Block &dst = o_in_q8[t * 128 + blk];
    reinterpret_cast<signed char *>(&dst.q0)[lane] = q;
    if (!lane) dst.d = sc;
}

struct Top3Out {
    int top1[BLOCK_SIZE - 1];
    int top2[BLOCK_SIZE - 1];
    int top3[BLOCK_SIZE - 1];
    float gap[BLOCK_SIZE - 1];
    float gap2[BLOCK_SIZE - 1]; // v1 - v3
};

__global__ void df_top3(const float *__restrict__ logits, const int *__restrict__ d2t_map,
                        Top3Out *__restrict__ out) {
    int pos = blockIdx.x; // 0..6
    int tid = threadIdx.x;
    const float *lg = logits + pos * DRAFT_VOCAB;
    float b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
    int i1 = 0, i2 = 0, i3 = 0;
    for (int i = tid; i < DRAFT_VOCAB; i += 256) {
        float v = lg[i];
        if (v > b1) { b3 = b2; i3 = i2; b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b3 = b2; i3 = i2; b2 = v; i2 = i; }
        else if (v > b3) { b3 = v; i3 = i; }
    }
    __shared__ float sv1[256], sv2[256], sv3[256];
    __shared__ int si1[256], si2[256], si3[256];
    sv1[tid] = b1; si1[tid] = i1;
    sv2[tid] = b2; si2[tid] = i2;
    sv3[tid] = b3; si3[tid] = i3;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            float bv[3] = {sv1[tid], sv2[tid], sv3[tid]};
            int bi[3] = {si1[tid], si2[tid], si3[tid]};
            float ov[3] = {sv1[tid + step], sv2[tid + step], sv3[tid + step]};
            int oi[3] = {si1[tid + step], si2[tid + step], si3[tid + step]};
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                float v = ov[k]; int id = oi[k];
                if (v > bv[0]) { bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=id; }
                else if (v > bv[1]) { bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=id; }
                else if (v > bv[2]) { bv[2]=v; bi[2]=id; }
            }
            sv1[tid] = bv[0]; si1[tid] = bi[0];
            sv2[tid] = bv[1]; si2[tid] = bi[1];
            sv3[tid] = bv[2]; si3[tid] = bi[2];
        }
        __syncthreads();
    }
    if (!tid) {
        out->top1[pos] = d2t_map[si1[0]];
        out->top2[pos] = d2t_map[si2[0]];
        out->top3[pos] = d2t_map[si3[0]];
        out->gap[pos] = sv1[0] - sv2[0];
        out->gap2[pos] = sv1[0] - sv3[0];
    }
}

class DFlashEngine {
public:
    // Host-side mmap of safetensors embed_tokens.weight (BF16) -> 0 MiB VRAM!
    int emb_fd = -1;
    void *emb_mmap = nullptr;
    size_t emb_mmap_size = 0;
    const unsigned short *emb_bf16 = nullptr;
    std::vector<uint8_t> h_t2d;

    // Single contiguous GPU slab for weights + KV + scratch
    void *d_weights_slab = nullptr;
    int *d_d2t = nullptr;
    float *d_mask_emb = nullptr;
    float *d_hidden_norm = nullptr;
    float *d_norm = nullptr;
    Q4Mat fc;
    struct Layer {
        float *in_ln, *q_norm, *k_norm, *post_ln;
        Q4Mat qkv, o, gate_up, down;
    } layers[N_LAYERS];
    Q4Mat lm_head;

    // KV cache [N_LAYERS, MAX_CTX, D_KV] FP16 (20 MiB total!)
    __half *d_k_cache = nullptr;
    __half *d_v_cache = nullptr;

    // Scratch buffers
    unsigned short *d_anchor_bf16 = nullptr; // [2048]
    float *d_h = nullptr;                    // [MAX_INGEST * 2048]
    float *d_qkv = nullptr;                  // [BLOCK_SIZE * 5120]
    float *d_ctx_kv = nullptr;               // [MAX_INGEST * 1024]
    float *d_gu = nullptr;                   // [BLOCK_SIZE * 12288]
    float *d_logits = nullptr;               // [7 * 32000]
    Q8Block *d_q8 = nullptr;                 // [MAX_INGEST * 320] (~1.4 MiB)
    Top3Out *d_out = nullptr;
    Top3Out *h_out = nullptr;
    int ctx_len = 0;

    // Captured target hidden states [5][MAX_INGEST * 2048]
    float *d_hs[5]{};

    ~DFlashEngine() {
        if (emb_mmap) munmap(emb_mmap, emb_mmap_size);
        if (emb_fd >= 0) close(emb_fd);
        if (d_weights_slab) cudaFree(d_weights_slab);
        if (d_k_cache) cudaFree(d_k_cache);
        if (d_v_cache) cudaFree(d_v_cache);
        if (d_anchor_bf16) cudaFree(d_anchor_bf16);
        if (d_h) cudaFree(d_h);
        if (d_qkv) cudaFree(d_qkv);
        if (d_ctx_kv) cudaFree(d_ctx_kv);
        if (d_gu) cudaFree(d_gu);
        if (d_logits) cudaFree(d_logits);
        if (d_q8) cudaFree(d_q8);
        if (d_out) cudaFree(d_out);
        if (h_out) cudaFreeHost(h_out);
        for (int i = 0; i < 5; i++) if (d_hs[i]) cudaFree(d_hs[i]);
    }

    void load(const char *q4_path, const char *safetensors_path) {
        // 1. Mmap safetensors for BF16 embed_tokens.weight (0 VRAM!)
        emb_fd = open(safetensors_path, O_RDONLY);
        if (emb_fd < 0) throw std::runtime_error(std::string("Cannot open ") + safetensors_path);
        struct stat st{};
        fstat(emb_fd, &st);
        emb_mmap_size = size_t(st.st_size);
        emb_mmap = mmap(nullptr, emb_mmap_size, PROT_READ, MAP_PRIVATE, emb_fd, 0);
        if (emb_mmap == MAP_FAILED) { emb_mmap = nullptr; throw std::runtime_error("mmap failed"); }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, emb_mmap, 8);
        std::string hdr(static_cast<const char *>(emb_mmap) + 8, hdr_len);
        auto pos = hdr.find("\"embed_tokens.weight\"");
        if (pos == std::string::npos) throw std::runtime_error("embed_tokens.weight missing");
        auto off_pos = hdr.find("\"data_offsets\":[", pos);
        if (off_pos == std::string::npos) throw std::runtime_error("data_offsets missing");
        uint64_t data_off = std::strtoull(hdr.c_str() + off_pos + 16, nullptr, 10);
        emb_bf16 = reinterpret_cast<const unsigned short *>(
            static_cast<const char *>(emb_mmap) + 8 + hdr_len + data_off);

        // 2. Read packed Q4 file
        FILE *f = std::fopen(q4_path, "rb");
        if (!f) throw std::runtime_error(std::string("Cannot open ") + q4_path);
        std::fseek(f, 0, SEEK_END);
        size_t fsz = size_t(std::ftell(f));
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> raw(fsz);
        if (std::fread(raw.data(), 1, fsz, f) != fsz) throw std::runtime_error("short read");
        std::fclose(f);
        if (fsz < 9 || std::memcmp(raw.data(), "DF30Q4C8\n", 9) != 0)
            throw std::runtime_error("bad DF30Q4C8 magic");

        size_t p = 9;
        // Host copy of t2d (after d2t)
        h_t2d.resize(TARGET_VOCAB);
        // Compute GPU slab size (everything after magic, skipping t2d which stays on host)
        // Layout in file: d2t(128K), t2d(151936B), mask_emb, norms, mats...
        size_t d2t_bytes = DRAFT_VOCAB * sizeof(int);
        size_t t2d_bytes = TARGET_VOCAB;
        std::memcpy(h_t2d.data(), raw.data() + p + d2t_bytes, t2d_bytes);

        size_t gpu_bytes = (fsz - 9 - t2d_bytes) + 4096; // alignment padding
        df_check(cudaMalloc(&d_weights_slab, gpu_bytes), "alloc weights");
        char *cur = static_cast<char *>(d_weights_slab);
        auto take_gpu = [&](size_t bytes) -> void * {
            // 16-byte align
            uintptr_t addr = (reinterpret_cast<uintptr_t>(cur) + 15) & ~uintptr_t(15);
            cur = reinterpret_cast<char *>(addr);
            if (p + bytes > fsz) throw std::runtime_error("truncated q4");
            df_check(cudaMemcpy(cur, raw.data() + p, bytes, cudaMemcpyHostToDevice), "copy weight");
            void *ret = cur;
            cur += bytes;
            p += bytes;
            return ret;
        };
        auto take_mat = [&](int rows, int cols) -> Q4Mat {
            int blocks = cols / 32;
            Q4Mat m;
            m.rows = rows;
            m.blocks = blocks;
            m.scales = static_cast<__half *>(take_gpu(size_t(rows) * blocks * 2));
            m.packed = static_cast<int4 *>(take_gpu(size_t(rows) * blocks * 16));
            return m;
        };

        d_d2t = static_cast<int *>(take_gpu(d2t_bytes));
        p += t2d_bytes; // skip t2d
        d_mask_emb = static_cast<float *>(take_gpu(D_MODEL * 4));
        d_hidden_norm = static_cast<float *>(take_gpu(D_MODEL * 4));
        d_norm = static_cast<float *>(take_gpu(D_MODEL * 4));
        fc = take_mat(D_MODEL, 5 * D_MODEL);
        for (int i = 0; i < N_LAYERS; i++) {
            layers[i].in_ln = static_cast<float *>(take_gpu(D_MODEL * 4));
            layers[i].q_norm = static_cast<float *>(take_gpu(HEAD_DIM * 4));
            layers[i].k_norm = static_cast<float *>(take_gpu(HEAD_DIM * 4));
            layers[i].post_ln = static_cast<float *>(take_gpu(D_MODEL * 4));
            layers[i].qkv = take_mat(D_QKV, D_MODEL);
            layers[i].o = take_mat(D_MODEL, D_Q);
            layers[i].gate_up = take_mat(2 * D_FF, D_MODEL);
            layers[i].down = take_mat(D_MODEL, D_FF);
        }
        lm_head = take_mat(DRAFT_VOCAB, D_MODEL);
        if (p != fsz) throw std::runtime_error("extra bytes in q4 file");

        // 3. Allocate KV cache & scratch
        size_t kv_bytes = size_t(N_LAYERS) * MAX_CTX * D_KV * sizeof(__half);
        df_check(cudaMalloc(&d_k_cache, kv_bytes), "alloc k_cache");
        df_check(cudaMalloc(&d_v_cache, kv_bytes), "alloc v_cache");
        df_check(cudaMalloc(&d_anchor_bf16, D_MODEL * sizeof(unsigned short)), "alloc anchor");
        df_check(cudaMalloc(&d_h, size_t(MAX_INGEST) * D_MODEL * sizeof(float)), "alloc h");
        df_check(cudaMalloc(&d_qkv, size_t(BLOCK_SIZE) * D_QKV * sizeof(float)), "alloc qkv");
        df_check(cudaMalloc(&d_ctx_kv, size_t(MAX_INGEST) * 2 * D_KV * sizeof(float)), "alloc ctx_kv");
        df_check(cudaMalloc(&d_gu, size_t(BLOCK_SIZE) * 2 * D_FF * sizeof(float)), "alloc gu");
        df_check(cudaMalloc(&d_logits, size_t(BLOCK_SIZE - 1) * DRAFT_VOCAB * sizeof(float)), "alloc logits");
        df_check(cudaMalloc(&d_q8, size_t(MAX_INGEST) * 320 * sizeof(Q8Block)), "alloc q8");
        df_check(cudaMalloc(&d_out, sizeof(Top3Out)), "alloc out");
        df_check(cudaMallocHost(&h_out, sizeof(Top3Out)), "alloc h_out");
        for (int i = 0; i < 5; i++)
            df_check(cudaMalloc(&d_hs[i], size_t(MAX_INGEST) * D_MODEL * sizeof(float)), "alloc hs");
    }

    void reset() { ctx_len = 0; }

    // Ingest n new verified tokens whose 5 target hidden states are in d_hs[0..4][row_off .. row_off+n-1]
    void ingest_context_range(int row_off, int n, cudaStream_t st) {
        if (n <= 0) return;
        if (row_off < 0 || row_off + n > MAX_INGEST || ctx_len + n > MAX_CTX)
            throw std::runtime_error("DFlash ingest out of bounds");
        // 1. Concat + Q8 quantize [n, 10240]
        df_cat_q8<<<dim3(320, n), 32, 0, st>>>(d_hs[0], d_hs[1], d_hs[2], d_hs[3], d_hs[4], d_q8, row_off);
        // 2. fc: [n, 2048]
        launch_q4<false>(fc, d_q8, d_h, n, st);
        // 3. hidden_norm + Q8 quantize -> d_q8[n, 64]
        df_rms_q8<<<n, 256, 0, st>>>(d_h, d_hidden_norm, d_q8);
        // 4. For each layer, project K & V (rows 4096..5119 of qkv) + k_norm + RoPE -> KV cache
        for (int i = 0; i < N_LAYERS; i++) {
            launch_q4<false>(layers[i].qkv, d_q8, d_ctx_kv, n, st, D_Q, 2 * D_KV, 2 * D_KV);
            __half *kc = d_k_cache + size_t(i) * MAX_CTX * D_KV;
            __half *vc = d_v_cache + size_t(i) * MAX_CTX * D_KV;
            df_ctx_kv_store<<<dim3(N_KV_HEADS, n), 64, 0, st>>>(d_ctx_kv, layers[i].k_norm, kc, vc, ctx_len);
        }
        ctx_len += n;
    }

    void ingest_context(int n, cudaStream_t st) { ingest_context_range(0, n, st); }

    // Propose 7 draft tokens (top-3 + gaps) given anchor_id at position ctx_len
    void propose(int anchor_id, Top3Out &res, cudaStream_t st) {
        if (ctx_len + BLOCK_SIZE > MAX_CTX) throw std::runtime_error("DFlash ctx overflow");
        df_check(cudaMemcpyAsync(d_anchor_bf16, emb_bf16 + size_t(anchor_id) * D_MODEL,
                                 D_MODEL * sizeof(unsigned short), cudaMemcpyHostToDevice, st), "cpy anchor");
        df_init_block_emb<<<dim3(8, BLOCK_SIZE), 256, 0, st>>>(d_anchor_bf16, d_mask_emb, d_h, BLOCK_SIZE);
        for (int i = 0; i < N_LAYERS; i++) {
            auto &L = layers[i];
            __half *kc = d_k_cache + size_t(i) * MAX_CTX * D_KV;
            __half *vc = d_v_cache + size_t(i) * MAX_CTX * D_KV;
            df_rms_q8<<<BLOCK_SIZE, 256, 0, st>>>(d_h, L.in_ln, d_q8);
            launch_q4<false>(L.qkv, d_q8, d_qkv, BLOCK_SIZE, st);
            df_blk_qkv_rope<<<dim3(N_HEADS + N_KV_HEADS, BLOCK_SIZE), 64, 0, st>>>(
                d_qkv, L.q_norm, L.k_norm, kc, vc, ctx_len);
            df_causal_attn_q8<<<dim3(N_HEADS, BLOCK_SIZE), 128, 0, st>>>(d_qkv, kc, vc, d_q8, ctx_len);
            launch_q4<true>(L.o, d_q8, d_h, BLOCK_SIZE, st);
            df_rms_q8<<<BLOCK_SIZE, 256, 0, st>>>(d_h, L.post_ln, d_q8);
            launch_q4<false>(L.gate_up, d_q8, d_gu, BLOCK_SIZE, st);
            df_swiglu_q8<<<dim3(192, BLOCK_SIZE), 32, 0, st>>>(d_gu, d_q8);
            launch_q4<true>(L.down, d_q8, d_h, BLOCK_SIZE, st);
        }
        // Final norm on positions 1..7 (7 rows!) -> lm_head -> top3
        df_rms_q8<<<BLOCK_SIZE - 1, 256, 0, st>>>(d_h + D_MODEL, d_norm, d_q8);
        launch_q4<false>(lm_head, d_q8, d_logits, BLOCK_SIZE - 1, st);
        df_top3<<<BLOCK_SIZE - 1, 256, 0, st>>>(d_logits, d_d2t, d_out);
        df_check(cudaMemcpyAsync(h_out, d_out, sizeof(Top3Out), cudaMemcpyDeviceToHost, st), "d2h top3");
        df_check(cudaStreamSynchronize(st), "sync propose");
        res = *h_out;
    }
};

} // namespace dflash
