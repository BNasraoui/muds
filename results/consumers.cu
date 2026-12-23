// Intervene on one contiguous part of a residual write at a time. Recreate
// Micro's reduction and require both the inverse RMS and local pack to match.
#define HIDDEN 4096
#define FF 12288
#define HEADS 32
#define Q5 1
#include "../gpu/kernels.cu"

struct Group { float scale; signed char q[32]; };
struct Counts { int bytes,exact[3],packed[3],same_inv[3],unchanged; };

__device__ __forceinline__ float inverse(const float *post,const float *pre,int start,int size) {
    float ss = 0;
    #pragma unroll
    for (int j=threadIdx.x;j<HIDDEN;j+=256) {
        float v = unsigned(j-start)<unsigned(size) ? pre[j] : post[j];
        ss += v*v;
    }
    return rsqrtf(reduce(ss)/float(HIDDEN)+1e-6f);
}

__device__ __forceinline__ bool differs(float x,const Group &original) {
    float peak = warp_reduce<true>(fabsf(x));
    int q = __float2int_rn(x*(peak ? 127.f/peak : 0.f));
    return q!=original.q[threadIdx.x%32] ||
           __float_as_uint(peak/127.f)!=__float_as_uint(original.scale);
}

template<int Size>
__device__ void probe(const float *post,const float *pre,const float *gain,
        const Group *expected,float inv,Counts *out) {
    constexpr int idx = Size==4 ? 0 : Size==8 ? 1 : 2;
    int lane = threadIdx.x%32;
    int same = 0,packed = 0,exact = 0;
    for (int start=0;start<HIDDEN;start+=Size) {
        float alt = inverse(post,pre,start,Size);
        if (threadIdx.x<32) {
            int b = start/32,j = b*32+lane;
            float x = (unsigned(j-start)<Size ? pre[j] : post[j])*alt*gain[j];
            bool equal = !__any_sync(0xffffffff,differs(x,expected[b]));
            same += alt==inv;
            packed += equal;
            exact += equal && alt==inv;
        }
    }
    if (!threadIdx.x) {
        out->exact[idx] = exact;
        out->packed[idx] = packed;
        out->same_inv[idx] = same;
    }
}

extern "C" __global__ void observe(const float *states,const float *norm,const Group *reference,
                                   Counts *results,int *bad) {
    __shared__ float pre[HIDDEN],post[HIDDEN];
    int site = blockIdx.y+1,t = blockIdx.x,tid = threadIdx.x;
    int s = (site-1)*gridDim.x+t;
    const Group *expected = reference+s*128;
    const float *input = states+s*HIDDEN;
    int offset = site==72 ? 0 : HIDDEN+(site/2)*(2*HIDDEN+256)+(site%2)*(HIDDEN+256);
    const float *gain = norm+offset;
    for (int j=tid;j<HIDDEN;j+=256) {
        pre[j] = input[j];
        post[j] = input[gridDim.x*HIDDEN+j];
    }
    __syncthreads();
    float inv = inverse(post,pre,0,0);
    int visible = 0,unchanged = 0;
    for (int j=tid;j<HIDDEN;j+=256) {
        if (differs(post[j]*inv*gain[j],expected[j/32])) atomicAdd(bad,1);
        unchanged += __float_as_uint(pre[j])==__float_as_uint(post[j]);
        float v = pre[j]*inv*gain[j];
        float peak = warp_reduce<true>(fabsf(post[j]*inv*gain[j]));
        int q = __float2int_rn(v*(peak ? 127.f/peak : 0.f));
        visible += q!=expected[j/32].q[j%32];
    }
    Counts *out = results+t*72+site-1;
    float different = reduce(float(visible));
    float no_write = reduce(float(unchanged));
    if (!tid) {
        out->bytes = HIDDEN-int(different);
        out->unchanged = int(no_write);
    }
    probe<4>(post,pre,gain,expected,inv,out);
    probe<8>(post,pre,gain,expected,inv,out);
    probe<32>(post,pre,gain,expected,inv,out);
}
