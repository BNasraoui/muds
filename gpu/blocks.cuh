#if Q5
// 8B projections share activation loads across R output rows and weight
// loads across T tokens. Every shape keeps the decode reduction order.
template<int Bits, int R, int T>
__device__ __forceinline__ void project8(const unsigned short *__restrict__ d,
                                         const unsigned *__restrict__ w,
                                         const Quant *__restrict__ x, float *__restrict__ y,
                                         int blocks, int rows, int pitch, int n) {
    int row = ((blockIdx.x*blockDim.x + threadIdx.x)/32)*R;
    int lane = threadIdx.x%32, first = blockIdx.y*T, plane = rows*blocks;
    float acc[T][R] = {};
    for (int b = lane; b < blocks; b += 32) {
        int a[R][8];
        float scale[R], extra[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            int i = (row+r)*blocks+b;
            if (Bits == 4) {
                affine(d, w, i, plane, scale[r], extra[r]);
            } else if (Bits == 6) {
                unsigned s = reinterpret_cast<const unsigned *>(d)[i];
                float base = from_half(s & 65535);
                scale[r] = base * (signed char)(s >> 16);
                extra[r] = base * (signed char)(s >> 24);
            } else {
                scale[r] = from_half(d[i]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned v = (w[i+(j%4)*plane] >> (j/4*4)) & 0x0f0f0f0fu;
                if (Bits == 5) {
                    unsigned negative = (w[i+4*plane] >> j) & 0x01010101u;
                    v |= negative * 0xf0u;
                } else if (Bits == 6) {
                    unsigned hi = (w[i+(4+j/4)*plane] >> (j%4*2)) & 0x03030303u;
                    v |= (hi<<4) | ((hi & 0x02020202u)*0x60u);
                }
                a[r][j] = v;
            }
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const Quant &token = x[first+t];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int dot[2] = {};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int k = Bits == 6 ? j/4 : 0;
                    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(dot[k])
                        : "r"(a[r][j]), "r"(token.words[b+j*stride]), "r"(dot[k]));
                }
                float factor = token.scale[b];
                if (Bits == 4) {
                    float q = fmaf(float(dot[0]), scale[r], -float(token.sum[b])*extra[r]);
                    acc[t][r] = fmaf(q, factor, acc[t][r]);
                } else {
                    acc[t][r] = fmaf(float(dot[0]), scale[r]*factor, acc[t][r]);
                    if (Bits == 6)
                        acc[t][r] = fmaf(float(dot[1]), extra[r]*factor, acc[t][r]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = warp_reduce(acc[t][r]);
            if (!lane && first+t < n) y[(first+t)*pitch+row+r] = v;
        }
    }
}

#define PROJECT(B,R,T) \
    extern "C" __global__ void q##B##_##R##x##T(const unsigned short *d, const unsigned *w, \
            const Quant *x, float *y, int blocks, int rows, int pitch, int n) { \
        project8<B,R,T>(d,w,x,y,blocks,rows,pitch,n); \
    }
#define TILES(B) \
    PROJECT(B,2,1) PROJECT(B,4,2) PROJECT(B,4,3) PROJECT(B,8,4) \
    PROJECT(B,4,6) PROJECT(B,4,8) PROJECT(B,4,16)
TILES(4)
TILES(5)
TILES(6)
#endif
