#define HIDDEN 4096
#define FF 12288
#define HEADS 32
#define Q5 1
#include "../gpu/kernels.cu"

// Scatter compact vocabulary results back into the original token order.
extern "C" __global__ void expand_head(const unsigned *compact,const int *index,unsigned *out) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<151936) out[i] = compact[index[i]];
}

constexpr int blocks = 128, plane = 2*FF*blocks;
template<int Bits>
__device__ __forceinline__ unsigned operand(const unsigned *w,int i,int j) {
    unsigned a = (w[i+(j%4)*plane]>>(4*(j/4)))&0x0f0f0f0fu;
    if (Bits==5) a |= ((w[i+4*plane]>>j)&0x01010101u)*0xf0u;
    return a;
}

__device__ __forceinline__ int dot4(unsigned q,int x,int acc) {
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(acc) : "r"(q),"r"(x),"r"(acc));
    return acc;
}

// One warp per disjoint pair. Dense leftovers follow paired rows in the
// same launch. Only the integer total is shared: each output retains its
// own scales, minimum correction, FMA order and shuffle tree.
template<int Bits,bool Paired,bool Late>
__device__ void project_pair(const unsigned short *d,const unsigned *w,const Quant *x,
                             float *y,const uint2 *order,const unsigned *header,
                             const unsigned *correction) {
    int pair = blockIdx.x*4+threadIdx.x/32,lane = threadIdx.x%32;
    uint2 plan = order[pair];
    int row[2] = {int(plan.x&65535),int(plan.x>>16)};
    float acc[2] = {};
    for (int b=lane; b<blocks; b+=32) {
        int a = row[0]*blocks+b,t = row[1]*blocks+b;
        int base = 0,other = 0;
        #pragma unroll
        for (int j=0; j<8; ++j) {
            int v = x->words[b+j*stride];
            base = dot4(operand<Bits>(w,a,j),v,base);
            if (!Paired) other = dot4(operand<Bits>(w,t,j),v,other);
        }
        if (Paired) {
            unsigned h = header[pair*blocks+b], pos = plan.y+(h>>16);
            int c = int((h>>8)&63)-32;
            other = ((h&16384) ? -base : base)+c*x->sum[b];
            unsigned mask = h&255;
            while (mask) {
                int j = __ffs(mask)-1;
                other = dot4(correction[pos++],x->words[b+j*stride],other);
                mask &= mask-1;
            }
        }
        float q[2],factor[2];
        #pragma unroll
        for (int k=0; k<2; ++k) {
            int i = k ? t : a;
            q[k] = float(k ? other : base);
            factor[k] = x->scale[b];
            if (Bits==4) {
                float scale,bias;
                affine(d,w,i,plane,scale,bias);
                q[k] = fmaf(q[k],scale,-float(x->sum[b])*bias);
            } else factor[k] *= from_half(d[i]);
        }
        acc[0] = fmaf(q[0],factor[0],acc[0]);
        if (Late) acc[1] += __fmul_rn(q[1],factor[1])-__fmul_rn(q[0],factor[0]);
        else acc[1] = fmaf(q[1],factor[1],acc[1]);
    }
    float first = warp_reduce(acc[0]),second = warp_reduce(acc[1]);
    if (!lane) {
        y[row[0]] = first;
        y[row[1]] = Late ? first+second : second;
    }
}

#define PAIRS(B) \
extern "C" __global__ void pairs##B(const unsigned short *d,const unsigned *w,const Quant *x, \
            float *y,const uint2 *order,const unsigned *h,const unsigned *c,int pairs,int late) { \
    if (blockIdx.x*4>=pairs) project_pair<B,false,false>(d,w,x,y,order,h,c); \
    else if (late) project_pair<B,true,true>(d,w,x,y,order,h,c); \
    else project_pair<B,true,false>(d,w,x,y,order,h,c); \
}
PAIRS(4)
PAIRS(5)

// Put dense rows first, leaving the original per-row scales and bias
// metadata for the table rows at the end. The audit keeps both layouts.
extern "C" __global__ void book_layout(const unsigned short *d,const unsigned *w,
        unsigned short *dest,unsigned *out,const int *order,int bits,int dense) {
    int b = threadIdx.x,r = blockIdx.x;
    int i = r*blocks+b,src = order[r]*blocks+b;
    dest[i] = d[src];
    if (r<dense)
        for (int j=0; j<bits; ++j) out[i+j*plane] = w[src+j*plane];
    if (bits==4 && b%8==0) out[4*plane+i/8] = w[4*plane+src/8];
}

// Table entries in a warp all use the same input segment. Padding ensures
// that no entry crosses the 32-code scale boundary. An 8- or 16-code
// signed Q5 subtotal fits in int16; the complete 32-code sum needs int32.
template<int W> struct Fragment { int q[W/4]; };
template<> struct alignas(8) Fragment<8> { int q[2]; };
template<> struct alignas(16) Fragment<16> { int q[4]; };
template<int W,class Sum>
__device__ void fill_book(const Fragment<W> *data,const int *positions,const Quant *x,Sum *table,int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int pos = positions[i/32],b = pos/(32/W),j = (pos%(32/W))*(W/4);
    Fragment<W> f = data[i];
    int dot = 0;
    #pragma unroll
    for (int k=0; k<W/4; ++k) dot = dot4(f.q[k],x->words[b+(j+k)*stride],dot);
    table[i] = Sum(dot);
}

template<int W> struct alignas(64/W) Indices { unsigned short id[32/W]; };
template<int W,class Sum>
__device__ void read_book(const unsigned short *d,const unsigned *w,const Quant *x,
        const Indices<W> *index,const int *base,const Sum *__restrict__ table,
        const int *order,const float *tmp,float *out,int dense,int bits) {
    int tid = blockIdx.x*blockDim.x+threadIdx.x;
    // Dense rows are already computed; scatter them alongside the lookups.
    if (tid<dense) out[order[tid]] = tmp[tid];
    int r = tid/32,lane = tid%32;
    if (r>=2*FF-dense) return;
    float acc = 0;
    #pragma unroll
    for (int b=lane; b<blocks; b+=32) {
        int i = (dense+r)*blocks+b;
        Indices<W> refs = index[r*blocks+b];
        int start = base[b],dot = 0;
        #pragma unroll
        for (int j=0; j<32/W; ++j) dot += table[start+refs.id[j]];
        if (bits==4) {
            float scale,bias;
            affine(d,w,i,plane,scale,bias);
            acc = fmaf(fmaf(float(dot),scale,-float(x->sum[b])*bias),x->scale[b],acc);
        } else acc = fmaf(float(dot),from_half(d[i])*x->scale[b],acc);
    }
    float result = warp_reduce(acc);
    if (!lane) out[order[dense+r]] = result;
}

#define BOOK(W,S) \
extern "C" __global__ void fill##W(const Fragment<W> *q,const int *pos,const Quant *x,S *lut,int n) { \
    fill_book<W>(q,pos,x,lut,n); \
} \
extern "C" __global__ void lookup##W(const unsigned short *d,const unsigned *w,const Quant *x, \
        const Indices<W> *idx,const int *base,const S *lut,const int *order,const float *tmp, \
        float *y,int dense,int bits) { \
    read_book<W>(d,w,x,idx,base,lut,order,tmp,y,dense,bits); \
}
BOOK(4,short)
BOOK(8,short)
BOOK(16,short)
BOOK(32,int)

// In the shared variant each CTA owns one lane of Micro's reduction.
// Transpose the scale metadata at setup; threads now walk output rows.
extern "C" __global__ void transpose_layout(const unsigned short *d,const unsigned *w,
        unsigned short *dest,unsigned *out,const int *order,int bits,int dense,uint2 *compact) {
    int b = threadIdx.x,r = blockIdx.x,n = 2*FF-dense;
    int src = order[dense+r]*blocks+b;
    if (compact) compact[b*n+r].y |= unsigned(d[src])<<16;
    else dest[dense*blocks+b*n+r] = d[src];
    if (bits==4 && b%8==0) out[4*plane+dense*blocks/8+(b/8)*n+r] = w[4*plane+src/8];
}

// Compact eight-code variant: four 12-bit indices and the row scale
// share one aligned load. The table itself uses the original 4/5 bits.
template<int W,int R,bool Compact=false,bool Reorder=false>
__device__ void shared_book(const unsigned short *d,const unsigned *w,const Quant *x,
        const Indices<W> *idx,const int *base,const Fragment<W> *codes,const int *positions,
        float *partial,int dense,int bits) {
    constexpr int N = 512*R;
    constexpr int capacity = Compact && R<=5 ? 4096 : 2*N;
    __shared__ int dots[capacity];
    int lane = Compact ? base[129+blockIdx.x] : blockIdx.x,t = threadIdx.x;
    // Keep the four 32-byte inputs for this lane in the reserved tail of
    // the table. The first barrier below makes them visible to all warps.
    int *ordered = dots+capacity-32;
    if (Reorder && t<128) {
        int b = lane+(t/32)*32;
        auto coords = reinterpret_cast<const unsigned char *>(positions+base[128]/32);
        int j = coords[b*32+t%32];
        unsigned v = x->words[b+(j/4)*stride];
        reinterpret_cast<unsigned char *>(ordered)[t] = v>>(8*(j%4));
    }
    float acc[R] = {};
    #pragma unroll 1
    for (int b=lane; b<128; b+=32) {
        int first = base[b],count = base[b+1]-first;
        __syncthreads();
        for (int j=t; j<count; j+=512) {
            int k = first+j,off = (positions[k/32]%(32/W))*(W/4);
            Fragment<W> f;
            if (Compact) {
                unsigned low = reinterpret_cast<const unsigned *>(codes)[k];
                f.q[0] = low&0x0f0f0f0fu;
                f.q[1] = (low>>4)&0x0f0f0f0fu;
                if (bits==5) {
                    unsigned signs = reinterpret_cast<const unsigned char *>(codes)[4*base[128]+k];
                    #pragma unroll
                    for (int h=0; h<2; ++h) {
                        unsigned nibble = (signs>>(4*h))&15u;
                        f.q[h] |= ((nibble*0x00204081u)&0x01010101u)*0xf0u;
                    }
                }
            } else f = codes[k];
            int v = 0;
            #pragma unroll
            for (int h=0; h<W/4; ++h) {
                int a = Reorder ? ordered[(b/32)*8+off+h] : x->words[b+(off+h)*stride];
                v = dot4(f.q[h],a,v);
            }
            dots[j] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int r=0; r<R; ++r) {
            int row = r*512+t;
            Indices<W> refs;
            unsigned s;
            if (Compact) {
                uint2 v = reinterpret_cast<const uint2 *>(idx)[b*N+row];
                refs.id[0] = v.x&4095;
                refs.id[1] = (v.x>>12)&4095;
                refs.id[2] = (v.x>>24)|((v.y&15)<<8);
                refs.id[3] = (v.y>>4)&4095;
                s = v.y>>16;
                if (R>5) {
                    #pragma unroll
                    for (int j=0; j<4; ++j) refs.id[j] += base[161+b*4+j];
                }
            } else {
                refs = idx[b*N+row];
                s = d[dense*blocks+b*N+row];
            }
            int dot = 0;
            #pragma unroll
            for (int j=0; j<32/W; ++j) dot += dots[refs.id[j]];
            if (bits==4) {
                unsigned m = w[4*plane+dense*blocks/8+(b/8)*N+row];
                float scale = from_half(m & 65535)*(s&255);
                float bias = from_half(m>>16)*(s>>8);
                acc[r] = fmaf(fmaf(float(dot),scale,-float(x->sum[b])*bias),x->scale[b],acc[r]);
            } else acc[r] = fmaf(float(dot),from_half(s)*x->scale[b],acc[r]);
        }
    }
    #pragma unroll
    for (int r=0; r<R; ++r) partial[lane*N+r*512+t] = acc[r];
}

#define SHARED(W,R) \
extern "C" __global__ void shared##W##_##R(const unsigned short *d,const unsigned *w,const Quant *x, \
        const Indices<W> *idx,const int *base,const Fragment<W> *data,const int *pos, \
        float *partial,int dense,int bits) { \
    shared_book<W,R>(d,w,x,idx,base,data,pos,partial,dense,bits); \
}
SHARED(4,8)
SHARED(8,4)
SHARED(8,8)
SHARED(16,4)
SHARED(16,8)
SHARED(32,4)

#define COMPACT(Name,R,Ordered) \
extern "C" __global__ void Name##8_##R(const unsigned short *d,const unsigned *w,const Quant *x, \
        const Indices<8> *idx,const int *base,const Fragment<8> *data,const int *pos, \
        float *partial,int dense,int bits) { \
    shared_book<8,R,true,Ordered>(d,w,x,idx,base,data,pos,partial,dense,bits); \
}
COMPACT(compact,4,false)
COMPACT(compact,5,false)
COMPACT(compact,8,false)
COMPACT(ordered,4,true)
COMPACT(ordered,8,true)

extern "C" __global__ void finish_book(const float *partial,const int *order,
                                       const float *tmp,float *out,int dense) {
    __shared__ float tile[32][33];
    int t = threadIdx.x,lane = t%32,warp = t/32,n = order ? 2*FF-dense : HIDDEN;
    int start = blockIdx.x*32;
    for (int i=blockIdx.x*256+t; i<dense; i+=256*gridDim.x) out[order[i]] = tmp[i];
    #pragma unroll
    for (int i=warp; i<32; i+=8) tile[i][lane] = partial[i*n+start+lane];
    __syncthreads();
    #pragma unroll
    for (int i=warp; i<32; i+=8) {
        float v = warp_reduce(tile[lane][i]);
        if (!lane) out[order ? order[dense+start+i] : start+i] = v;
    }
}

extern "C" __global__ void down_scales(const unsigned short *d,uint2 *refs) {
    int b = threadIdx.x,r = blockIdx.x;
    refs[b*HIDDEN+r].y |= unsigned(d[r*stride+b])<<16;
}

// The down projection has only 4096 output rows. Share four DP4As per
// group across all of them, retaining the other four in packed Q5 form.
template<bool Packed>
__device__ void down_dots(const Quant *x,const unsigned char *coords,const int *starts,
        const uint2 *refs,const uint2 *low,const unsigned short *signs,const int *codes,float *partial) {
    __shared__ int dots[8096],ordered[96];
    int lane = blockIdx.x,t = threadIdx.x;
    if (t<384) {
        int b = lane+(t/32)*32,j = coords[b*32+t%32];
        unsigned v = x->words[b+(j/4)*stride];
        reinterpret_cast<unsigned char *>(ordered)[t] = v>>(8*(j%4));
    }
    float acc[8] = {};
    #pragma unroll 1
    for (int b=lane; b<stride; b+=32) {
        const int *p = starts+5*b,*input = ordered+8*(b/32);
        __syncthreads();
        for (int i=p[0]+t; i<p[4]; i+=512) {
            int j = (i>=p[1])+(i>=p[2])+(i>=p[3]);
            unsigned word;
            if (Packed) {
                unsigned a = reinterpret_cast<const unsigned short *>(codes)[i];
                auto plane = reinterpret_cast<const unsigned char *>(codes)+2*starts[stride*5-1];
                unsigned neg = (plane[i/2]>>(4*(i%2)))&15;
                a = (a|(a<<8))&0x00ff00ffu;
                word = ((a|(a<<4))&0x0f0f0f0fu)|(((neg*0x00204081u)&0x01010101u)*0xf0u);
            } else word = codes[i];
            dots[i-p[0]] = dot4(word,input[j],0);
        }
        __syncthreads();
        #pragma unroll
        for (int r=0; r<8; ++r) {
            int i = b*HIDDEN+r*512+t;
            uint2 v = refs[i],q = low[i];
            unsigned neg = signs[i];
            int dot = dots[v.x&4095]+dots[p[1]-p[0]+((v.x>>12)&4095)]
                    + dots[p[2]-p[0]+((v.x>>24)|((v.y&15)<<8))]
                    + dots[p[3]-p[0]+((v.y>>4)&4095)];
            #pragma unroll
            for (int j=0; j<4; ++j) {
                unsigned a = ((j%2 ? q.y : q.x)>>(4*(j/2)))&0x0f0f0f0fu;
                unsigned mask = ((neg>>(4*j))&15)*0x00204081u;
                dot = dot4(a|((mask&0x01010101u)*0xf0u),input[4+j],dot);
            }
            acc[r] = fmaf(float(dot),from_half(v.y>>16)*x->scale[b],acc[r]);
        }
    }
    #pragma unroll
    for (int r=0; r<8; ++r) partial[lane*HIDDEN+r*512+t] = acc[r];
}

#define DOWN_BOOK(Name,Packed) \
extern "C" __global__ void Name(const Quant *x,const unsigned char *coords,const int *starts, \
        const uint2 *refs,const uint2 *low,const unsigned short *signs,const int *codes,float *partial) { \
    down_dots<Packed>(x,coords,starts,refs,low,signs,codes,partial); \
}
DOWN_BOOK(down_book,false)
DOWN_BOOK(down_packed,true)

// Keep the scale with the always-live 16 weights. Nothing from an empty
// octet's index or code planes is needed, including its sign bits.
extern "C" __global__ void joint_scales(const unsigned short *d,const unsigned short *signs,unsigned *meta) {
    int b = threadIdx.x,r = blockIdx.x,i = b*HIDDEN+r;
    meta[i] = signs[i] | (unsigned(d[r*stride+b])<<16);
}

__device__ __forceinline__ unsigned signed_nibbles(unsigned a,unsigned signs) {
    unsigned mask = ((signs&15)*0x00204081u)&0x01010101u;
    return (a&0x0f0f0f0fu)|(mask*0xf0u);
}

template<bool Skip,bool Share,int R>
__device__ void joint_dots(const Quant *x,const unsigned char *coords,const int *starts,
        const unsigned char *pairs,const uint2 *low,const unsigned *meta,const unsigned short *codes,
        float *partial) {
    constexpr int plane = stride*HIDDEN;
    __shared__ int dots[Share ? 8096 : 1],ordered[96];
    constexpr int threads = R==8 ? 512 : 256;
    int lane = blockIdx.x%32,t = threadIdx.x;
    int row = blockIdx.x/32*(threads*R)+t;
    for (int i=t;i<384;i+=threads) {
        int b = lane+(i/32)*32,j = coords[b*32+i%32];
        reinterpret_cast<unsigned char *>(ordered)[i] = unsigned(x->words[b+(j/4)*stride])>>(8*(j%4));
    }
    float acc[R] = {};
    __syncthreads();
    #pragma unroll 1
    for (int b=lane;b<stride;b+=32) {
        const int *p = starts+5*b,*input = ordered+8*(b/32);
        int dot[R] = {};
        #pragma unroll
        for (int pair=0;pair<2;++pair) {
            int a = input[2*pair],c = input[2*pair+1];
            // All 512 threads agree: a zero pair skips both table builds
            // and all 4096 consumers. Even one live byte takes the full path.
            if (Skip && !(a|c)) continue;
            int mid = 0;
            if (Share) {
                int first = p[2*pair],limit = p[2*pair+2];
                mid = p[2*pair+1]-first;
                auto sign = reinterpret_cast<const unsigned char *>(codes+starts[stride*5-1]);
                __syncthreads();
                for (int i=first+t;i<limit;i+=threads) {
                    unsigned v = codes[i],neg = sign[i/2]>>(4*(i%2));
                    v = (v|(v<<8))&0x00ff00ffu;
                    dots[i-first] = dot4(signed_nibbles(v|(v<<4),neg),i-first<mid ? a : c,0);
                }
                __syncthreads();
            }
            #pragma unroll
            for (int r=0;r<R;++r) {
                int i = pair*plane+b*HIDDEN+r*threads+row;
                if (Share) {
                    unsigned id = reinterpret_cast<const unsigned short *>(pairs)[i]
                                | (unsigned(pairs[4*plane+i])<<16);
                    dot[r] += dots[id&4095]+dots[mid+(id>>12)];
                } else {
                    unsigned v = reinterpret_cast<const unsigned *>(pairs)[i],neg = pairs[8*plane+i];
                    dot[r] = dot4(signed_nibbles(v,neg),a,dot[r]);
                    dot[r] = dot4(signed_nibbles(v>>4,neg>>4),c,dot[r]);
                }
            }
        }
        #pragma unroll
        for (int r=0;r<R;++r) {
            int i = b*HIDDEN+r*threads+row;
            uint2 q = low[i];
            unsigned m = meta[i];
            #pragma unroll
            for (int j=0;j<4;++j) {
                unsigned v = (j%2 ? q.y : q.x)>>(4*(j/2));
                dot[r] = dot4(signed_nibbles(v,m>>(4*j)),input[4+j],dot[r]);
            }
            acc[r] = fmaf(float(dot[r]),from_half(m>>16)*x->scale[b],acc[r]);
        }
    }
    #pragma unroll
    for (int r=0;r<R;++r) partial[lane*HIDDEN+r*threads+row] = acc[r];
}

#define JOINT(Name,Skip,Share,R) \
extern "C" __global__ void Name(const Quant *x,const unsigned char *coords,const int *starts, \
        const unsigned char *pairs,const uint2 *low,const unsigned *meta,const unsigned short *codes,float *partial) { \
    joint_dots<Skip,Share,R>(x,coords,starts,pairs,low,meta,codes,partial); \
}
JOINT(joint_skip,true,false,8)
JOINT(joint_skip4,true,false,4)
JOINT(joint_skip2,true,false,2)
JOINT(joint_share,false,true,8)
JOINT(joint_both,true,true,8)
