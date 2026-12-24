#pragma once

struct Staged3 {
    int words[4][128];
    float scales[4][128];
    __device__ void load(const Q8 *x,int j) {
        #pragma unroll
        for (int i=0;i<4;i++) {
            auto &v=x[4*(j/8)+i];
            words[i][j]=v.q[j%8];
            scales[i][j]=__half2float(v.d);
        }
    }
    __device__ float dot(const Q3 &w,int j) const {
        int x[4];
        float d[4];
        #pragma unroll
        for (int i=0;i<4;i++) {
            x[i]=words[i][j];
            d[i]=scales[i][j];
        }
        return product(w,j%16,x,d);
    }
};

#ifdef MICRO_ROUTED
// Four positions give exactly 32 router entries. Within each CTA all
// warps find the same mask. Only the first occurrence owns the tile,
// and scatters each product back to its own position in router order.
template<class W>
__global__ void multi_routed(const W *__restrict__ data,const Q8 *__restrict__ input,
                             const int *__restrict__ ids,float *out) {
    constexpr bool down=sizeof(W)==144;
    constexpr int width=down?16:32,rows=down?2048:768,items=down?48:128;
    using Buffer=std::conditional_t<down,Staged4,Staged3>;
    int rank=threadIdx.x%32;
    int id=ids[128*(rank/8)+rank%8];
    int expert=__shfl_sync(0xffffffff,id,blockIdx.y);
    unsigned mask=__ballot_sync(0xffffffff,id==expert);
    if (__ffs(mask)-1!=int(blockIdx.y)) return;
    int count=__popc(mask);
    __shared__ Buffer buf[4];
    int row=blockIdx.x*(256/width)+threadIdx.x/width,lane=rank%width;
    auto w=data+expert*6144+row*(down?3:8);
    unsigned left=mask;
    int picks[4];
    #pragma unroll
    for (int i=0;i<4;i++) {
        int pos=__ffs(left)-1;
        picks[i]=pos;
        if (pos>=0 && threadIdx.x<items)
            buf[i].load(input+(down?32*pos:64*(pos/8)),threadIdx.x);
        left&=left-1;
    }
    __syncthreads();
    float sums[4]{};
    #pragma unroll 1
    for (int j=0;j<(down?3:4);j++) {
        int b=down?(j==1?2:j==2?1:0):2*j+lane/16;
        int p=down?16*b+lane:32*j+lane;
        #pragma unroll
        for (int i=0;i<4;i++) if (i<count)
            sums[i]=__fadd_rn(sums[i],buf[i].dot(w[b],p));
    }
    #pragma unroll
    for (int i=0;i<4;i++) if (i<count) {
        for (int s=width/2;s;s/=2) sums[i]+=__shfl_xor_sync(0xffffffff,sums[i],s,width);
        if (!lane) out[picks[i]*rows+row]=sums[i];
    }
}
#endif

// Independent accumulators keep the original four partials in order.
// Read the same weight for four positions before moving to the next block.
template<int blocks,class W>
__global__ void multi_dense(const W *__restrict__ data,const Q8 *__restrict__ input,float *dst) {
    constexpr bool six=sizeof(W)==210,three=sizeof(W)==110;
    using Buffer=std::conditional_t<three,Staged3,std::conditional_t<six,Staged6,Staged4>>;
    constexpr int items=blocks*(six?32:16);
    __shared__ Buffer buf[4];
    int first=4*blockIdx.y;
    for (int i=threadIdx.x;i<4*items;i+=256)
        buf[i/items].load(input+(first+i/items)*8*blocks,i%items);
    __syncthreads();
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    auto w=data+row*blocks;
    float sum[4]{};
    #pragma unroll 1
    for (int j=0;j<4;j++) {
        int p=32*j+lane;
        #pragma unroll
        for (int t=0;t<4;t++) {
            float v;
            if constexpr (six) {
                v=buf[t].dot(w[j],p,0);
                v=buf[t].dot(w[j+4],p+128,v);
            } else {
                v=buf[t].dot(w[p/16],p);
                if constexpr (blocks==16) v=__fadd_rn(v,buf[t].dot(w[p/16+8],p+128));
            }
            sum[t]=__fadd_rn(sum[t],v);
        }
    }
    #pragma unroll
    for (int t=0;t<4;t++) {
        for (int s=16;s;s/=2) sum[t]+=__shfl_xor_sync(0xffffffff,sum[t],s);
        if (!lane) dst[(first+t)*gridDim.x*8+row]=sum[t];
    }
}

#ifdef MICRO_FUSED
// Decode each weight block once, then dot across T staged positions in
// exact original FP32 reduction order.
__device__ __forceinline__ void decode_q3(const Q3 &w,int col,int wq[4],int ws[4],float &wd) {
    unsigned bits=pair(w.bits,col);
    unsigned neg=~pair(w.sign,col%8)>>(4*(col/8));
    int part=(col%8)/4;
    #pragma unroll
    for (int i=0;i<4;i++) {
        int low=(w.scales[part+2*i]>>(4*(col/8)))&15;
        int high=(w.scales[8+part+2*(i%2)]>>(4*(col/8)+2*(i/2)))&3;
        ws[i]=low+16*high-32;
        wq[i]=int(((bits>>(2*i))&0x03030303u)|(((neg>>i)&0x01010101u)*252u));
    }
    wd=__half2float(w.d);
}

__device__ __forceinline__ void decode_q4(const Q4 &w,int col_lane,int wa[2],int wb[2],int ws[2],int wm[2],
                                          float &wd,float &wmd) {
    int group=col_lane/4,col=col_lane%4;
    unsigned lo=w.bits[8*group+col],hi=w.bits[8*group+col+4];
    unsigned s=w.scales[group%2],m=w.scales[group%2+2],extra=w.scales[group%2+4];
    if (group>=2) {
        s=((s&0xc0c0)>>2)|(extra&0x0f0f);
        m=((m&0xc0c0)>>2)|((extra>>4)&0x0f0f);
    }
    #pragma unroll
    for (int i=0;i<2;i++) {
        wa[i]=int((lo>>(4*i))&0x0f0f0f0f);
        wb[i]=int((hi>>(4*i))&0x0f0f0f0f);
        ws[i]=int((s>>(8*i))&63);
        wm[i]=int((m>>(8*i))&63);
    }
    wd=__half2float(w.d);
    wmd=__half2float(w.m);
}

__device__ __forceinline__ void decode_q6(const Q6 &w,int lane,int wq[2],int ws[2],float &wd) {
    int half=lane/16,group=(lane%16)/8;
    unsigned lo=pair(w.low,lane),hi=pair(w.high,8*half+lane%8)>>(2*group);
    #pragma unroll
    for (int i=0;i<2;i++) {
        unsigned u=((lo>>(4*i))&0x0f0f0f0fu)|(((hi>>(4*i))&0x03030303u)<<4);
        wq[i]=int((u+0x60606060u)^0x80808080u);
        ws[i]=w.scales[8*half+(lane%16)/4+4*i];
    }
    wd=__half2float(w.d);
}

template<int T,int blocks,class W>
__global__ void multi_dense_wide(const W *__restrict__ data,const Q8 *__restrict__ input,float *dst) {
    constexpr bool six=sizeof(W)==210,three=sizeof(W)==110;
    int first=T*blockIdx.y;
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    auto w=data+row*blocks;
    float sum[T]{};
    if constexpr (three) {
        // Bank-conflict-free layout: sw[t][i][32*j + lane] maps lanes 0..31 to banks 0..31.
        __shared__ int sw[T][4][128];
        __shared__ float sd[T][64];
        for (int idx=threadIdx.x;idx<T*128;idx+=256) {
            int t=idx/128,p=idx%128,b0=4*(p/8),q=p%8;
            auto *x=input+(first+t)*64+b0;
            #pragma unroll
            for (int i=0;i<4;i++) {
                sw[t][i][p]=x[i].q[q];
                if (!q) sd[t][b0+i]=__half2float(x[i].d);
            }
        }
        __syncthreads();
        int col=lane%16;
        #pragma unroll 1
        for (int j=0;j<4;j++) {
            int p=32*j+lane,b=2*j+lane/16,b0=4*(p/8);
            int wq[4],ws[4];
            float wd;
            decode_q3(w[b],col,wq,ws,wd);
            #pragma unroll
            for (int t=0;t<T;t++) {
                float acc=0.0f;
                #pragma unroll
                for (int i=0;i<4;i++)
                    acc=__fmaf_rn(sd[t][b0+i],float(ws[i]*__dp4a(wq[i],sw[t][i][p],0)),acc);
                sum[t]=__fadd_rn(sum[t],__fmul_rn(wd,acc));
            }
        }
    } else if constexpr (six) {
        __shared__ int sw[T][2][256];
        __shared__ float sd[T][64];
        for (int idx=threadIdx.x;idx<T*256;idx+=256) {
            int t=idx/256,p=idx%256,q=p%8;
            int b0=4*(p/16)+(p%16)/8;
            auto *x=input+(first+t)*64+b0;
            #pragma unroll
            for (int i=0;i<2;i++) {
                sw[t][i][p]=x[2*i].q[q];
                if (!q) sd[t][b0+2*i]=__half2float(x[2*i].d);
            }
        }
        __syncthreads();
        int half=lane/16,group=(lane%16)/8;
        #pragma unroll 1
        for (int j=0;j<4;j++) {
            int p=32*j+lane,b0=8*j+4*half+group;
            int wq0[2],ws0[2],wq1[2],ws1[2];
            float wd0,wd1;
            decode_q6(w[j],lane,wq0,ws0,wd0);
            decode_q6(w[j+4],lane,wq1,ws1,wd1);
            #pragma unroll
            for (int t=0;t<T;t++) {
                float v0=0.0f,v1=0.0f;
                #pragma unroll
                for (int i=0;i<2;i++) {
                    v0=__fmaf_rn(sd[t][b0+2*i],float(ws0[i]*__dp4a(wq0[i],sw[t][i][p],0)),v0);
                    v1=__fmaf_rn(sd[t][b0+32+2*i],float(ws1[i]*__dp4a(wq1[i],sw[t][i][p+128],0)),v1);
                }
                float v=__fmaf_rn(wd0,v0,0.0f);
                v=__fmaf_rn(wd1,v1,v);
                sum[t]=__fadd_rn(sum[t],v);
            }
        }
    } else {
        // Bank-conflict-free Q4 layout: per-j staging of 32 (or 64) p-slots.
        constexpr int p_per_j=blocks==16?64:32;
        constexpr int b_per_j=blocks==16?32:16;
        __shared__ int sa[T][2][p_per_j];
        __shared__ int sb[T][2][p_per_j];
        __shared__ int sones[T][2][p_per_j];
        __shared__ float sd[T][b_per_j];
        int col_lane=lane%16,group=col_lane/4;
        #pragma unroll 1
        for (int j=0;j<4;j++) {
            for (int idx=threadIdx.x;idx<T*p_per_j;idx+=256) {
                int t=idx/p_per_j,lp=idx%p_per_j,c=lp%4;
                int lb_pair=2*(lp/4);
                int gb_pair=lp<32?(16*j+lb_pair):(64+16*j+lb_pair-16);
                auto *x=input+(first+t)*8*blocks+gb_pair;
                #pragma unroll
                for (int i=0;i<2;i++) {
                    int u=x[i].q[c],z=x[i].q[4+c];
                    sa[t][i][lp]=u;
                    sb[t][i][lp]=z;
                    sones[t][i][lp]=__dp4a(0x01010101,u,__dp4a(0x01010101,z,0));
                    if (!c) sd[t][lb_pair+i]=__half2float(x[i].d);
                }
            }
            __syncthreads();
            int b=2*j+lane/16;
            int wa0[2],wb0[2],ws0[2],wm0[2];
            float wd0,wmd0;
            decode_q4(w[b],col_lane,wa0,wb0,ws0,wm0,wd0,wmd0);
            int wa1[2],wb1[2],ws1[2],wm1[2];
            float wd1,wmd1;
            if constexpr (blocks==16) decode_q4(w[b+8],col_lane,wa1,wb1,ws1,wm1,wd1,wmd1);
            int lb0=8*(lane/16)+2*group;
            #pragma unroll
            for (int t=0;t<T;t++) {
                float s0=0.0f,m0=0.0f;
                #pragma unroll
                for (int i=0;i<2;i++) {
                    int z=__dp4a(wa0[i],sa[t][i][lane],0);
                    z=__dp4a(wb0[i],sb[t][i][lane],z);
                    float d=sd[t][lb0+i];
                    s0=__fmaf_rn(float(z*ws0[i]),d,s0);
                    m0=__fmaf_rn(float(sones[t][i][lane]*wm0[i]),d,m0);
                }
                float v=wd0*s0-wmd0*m0;
                if constexpr (blocks==16) {
                    float s1=0.0f,m1=0.0f;
                    #pragma unroll
                    for (int i=0;i<2;i++) {
                        int z=__dp4a(wa1[i],sa[t][i][lane+32],0);
                        z=__dp4a(wb1[i],sb[t][i][lane+32],z);
                        float d=sd[t][16+lb0+i];
                        s1=__fmaf_rn(float(z*ws1[i]),d,s1);
                        m1=__fmaf_rn(float(sones[t][i][lane+32]*wm1[i]),d,m1);
                    }
                    v=__fadd_rn(v,wd1*s1-wmd1*m1);
                }
                sum[t]=__fadd_rn(sum[t],v);
            }
            if (j<3) __syncthreads();
        }
    }
    #pragma unroll
    for (int t=0;t<T;t++) {
        for (int s=16;s;s/=2) sum[t]+=__shfl_xor_sync(0xffffffff,sum[t],s);
        if (!lane) dst[(first+t)*gridDim.x*8+row]=sum[t];
    }
}

// Cross-width fused GPU MoE pipeline (bit-exact with width=1).
// Compact active experts in moe_index so launches skip empty experts.
__global__ void moe_index(const int *__restrict__ ids,int width,int id_stride,
                          int *__restrict__ counts,unsigned short *__restrict__ picks,
                          int *__restrict__ active) {
    __shared__ int s_ids[64*8];
    __shared__ int n_active;
    int total=width*8;
    for (int i=threadIdx.x;i<total;i+=128)
        s_ids[i]=ids[(i/8)*id_stride+(i%8)];
    if (!threadIdx.x) n_active=0;
    __syncthreads();
    int e=threadIdx.x,cnt=0;
    for (int i=0;i<total;i++) {
        if (s_ids[i]==e) picks[e*64+cnt++]=static_cast<unsigned short>(i);
    }
    counts[e]=cnt;
    if (cnt) {
        int slot=atomicAdd(&n_active,1);
        active[slot+1]=e;
    }
    __syncthreads();
    if (!threadIdx.x) active[0]=n_active;
}

__global__ void moe_quant_q8_1(const float *__restrict__ src,Q8 *__restrict__ dst,int cols) {
    int row=blockIdx.y;
    int col=blockIdx.x*256+threadIdx.x;
    if (col>=cols) return;
    float xi=src[row*cols+col];
    float amax=fabsf(xi);
    float sum=xi;
    #pragma unroll
    for (int s=16;s>0;s>>=1) {
        amax=fmaxf(amax,__shfl_xor_sync(0xffffffff,amax,s,32));
        sum+=__shfl_xor_sync(0xffffffff,sum,s,32);
    }
    float d=amax/127.0f;
    signed char q=amax==0.0f?0:static_cast<signed char>(roundf(xi/d));
    int ib=row*(cols/32)+col/32;
    int iqs=col%32;
    reinterpret_cast<signed char *>(dst[ib].q)[iqs]=q;
    if (!iqs) {
        dst[ib].d=__float2half(d);
        dst[ib].sum=__float2half(sum);
    }
}

// 128 threads = 4 warps = 4 rows/CTA (matches w=1 grouped_gate<4,4,true>).
// Zero-bank-conflict sw[M][4][128] + sd[M][64] keeps occupancy high.
template<int M>
__global__ void moe_fused_gate_up(const Q3 *__restrict__ up,const Q3 *__restrict__ gate,
                                  const Q8 *__restrict__ input,const int *__restrict__ counts,
                                  const unsigned short *__restrict__ picks,const int *__restrict__ active,
                                  float *__restrict__ glu_out) {
    int slot=blockIdx.y;
    if (slot>=active[0]) return;
    int e=active[slot+1];
    int cnt=counts[e];
    int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    int col=lane%16;
    auto wu=up+(e*768+row)*8;
    auto wg=gate+(e*768+row)*8;
    __shared__ int sw[M][4][128];
    __shared__ float sd[M][64];
    __shared__ unsigned short sp[M];
    for (int base=0;base<cnt;base+=M) {
        int n=cnt-base<M?cnt-base:M;
        if (threadIdx.x<n) sp[threadIdx.x]=picks[e*64+base+threadIdx.x];
        __syncthreads();
        for (int idx=threadIdx.x;idx<n*128;idx+=128) {
            int t=idx/128,p=idx%128,b0=4*(p/8),q=p%8;
            auto *x=input+(int(sp[t])/8)*64+b0;
            #pragma unroll
            for (int i=0;i<4;i++) {
                sw[t][i][p]=x[i].q[q];
                if (!q) sd[t][b0+i]=__half2float(x[i].d);
            }
        }
        __syncthreads();
        float u[M]{},g[M]{};
        #pragma unroll 1
        for (int j=0;j<4;j++) {
            int p=32*j+lane,b=2*j+lane/16,b0=4*(p/8);
            int wq[4],ws[4];
            float wd;
            decode_q3(wu[b],col,wq,ws,wd);
            #pragma unroll
            for (int t=0;t<M;t++) if (t<n) {
                float acc=0.0f;
                #pragma unroll
                for (int i=0;i<4;i++)
                    acc=__fmaf_rn(sd[t][b0+i],float(ws[i]*__dp4a(wq[i],sw[t][i][p],0)),acc);
                u[t]=__fadd_rn(u[t],__fmul_rn(wd,acc));
            }
            decode_q3(wg[b],col,wq,ws,wd);
            #pragma unroll
            for (int t=0;t<M;t++) if (t<n) {
                float acc=0.0f;
                #pragma unroll
                for (int i=0;i<4;i++)
                    acc=__fmaf_rn(sd[t][b0+i],float(ws[i]*__dp4a(wq[i],sw[t][i][p],0)),acc);
                g[t]=__fadd_rn(g[t],__fmul_rn(wd,acc));
            }
        }
        #pragma unroll
        for (int t=0;t<M;t++) if (t<n) {
            for (int s=16;s;s/=2) {
                u[t]+=__shfl_xor_sync(0xffffffff,u[t],s);
                g[t]+=__shfl_xor_sync(0xffffffff,g[t],s);
            }
            if (!lane) glu_out[int(sp[t])*768+row]=u[t]*(g[t]/(1.0f+expf(-g[t])));
        }
        if (base+M<cnt) __syncthreads();
    }
}

// 128 threads = 8 half-warps = 8 rows/CTA (matches w=1 micro_tail<16>).
// Zero-bank-conflict sa/sb/sones[M][2][48] + sd[M][24] keeps registers <= 64.
template<int M>
__global__ void moe_fused_down(const Q4 *__restrict__ down,const Q8 *__restrict__ input,
                               const int *__restrict__ counts,const unsigned short *__restrict__ picks,
                               const int *__restrict__ active,float *__restrict__ out) {
    int slot=blockIdx.y;
    if (slot>=active[0]) return;
    int e=active[slot+1];
    int cnt=counts[e];
    int row=blockIdx.x*8+threadIdx.x/16,lane=threadIdx.x%16;
    int group=lane/4;
    auto w=down+(e*2048+row)*3;
    __shared__ int sa[M][2][48];
    __shared__ int sb[M][2][48];
    __shared__ int sones[M][2][48];
    __shared__ float sd[M][24];
    __shared__ unsigned short sp[M];
    for (int base=0;base<cnt;base+=M) {
        int n=cnt-base<M?cnt-base:M;
        if (threadIdx.x<n) sp[threadIdx.x]=picks[e*64+base+threadIdx.x];
        __syncthreads();
        for (int idx=threadIdx.x;idx<n*48;idx+=128) {
            int t=idx/48,p=idx%48,c=p%4,b0=2*(p/4);
            auto *x=input+int(sp[t])*24+b0;
            #pragma unroll
            for (int i=0;i<2;i++) {
                int u=x[i].q[c],z=x[i].q[4+c];
                sa[t][i][p]=u;
                sb[t][i][p]=z;
                sones[t][i][p]=__dp4a(0x01010101,u,__dp4a(0x01010101,z,0));
                if (!c) sd[t][b0+i]=__half2float(x[i].d);
            }
        }
        __syncthreads();
        float sum[M]{};
        #pragma unroll 1
        for (int j=0;j<3;j++) {
            int b=j==1?2:j==2?1:0;
            int p=16*b+lane,b0=8*b+2*group;
            int wa[2],wb[2],ws[2],wm[2];
            float wd,wmd;
            decode_q4(w[b],lane,wa,wb,ws,wm,wd,wmd);
            #pragma unroll
            for (int t=0;t<M;t++) if (t<n) {
                float s0=0.0f,m0=0.0f;
                #pragma unroll
                for (int i=0;i<2;i++) {
                    int z=__dp4a(wa[i],sa[t][i][p],0);
                    z=__dp4a(wb[i],sb[t][i][p],z);
                    float d=sd[t][b0+i];
                    s0=__fmaf_rn(float(z*ws[i]),d,s0);
                    m0=__fmaf_rn(float(sones[t][i][p]*wm[i]),d,m0);
                }
                sum[t]=__fadd_rn(sum[t],wd*s0-wmd*m0);
            }
        }
        #pragma unroll
        for (int t=0;t<M;t++) if (t<n) {
            for (int s=8;s;s/=2) sum[t]+=__shfl_xor_sync(0xffffffff,sum[t],s,16);
            if (!lane) out[int(sp[t])*2048+row]=sum[t];
        }
        if (base+M<cnt) __syncthreads();
    }
}
#endif
