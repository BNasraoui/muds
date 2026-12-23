// Draft-only vocabulary from already computed target block maxima.
// A request starts with a new mask; unused branches can contribute
// candidates but can never select an output.
struct Winner { float value; int id; };
constexpr int vocab=151936,groups=(vocab+255)/256;

extern "C" __global__ void collect(const Winner *w,unsigned *mask,float gap) {
    w+=blockIdx.x*groups;
    int j=threadIdx.x;
    __shared__ float top[256];
    float best=-3.4028234e38f;
    for (int i=j;i<groups;i+=256) best=fmaxf(best,w[i].value);
    top[j]=best;
    for (int m=128;m;m/=2) {
        __syncthreads();
        if (j<m) top[j]=fmaxf(top[j],top[j+m]);
    }
    __syncthreads();
    for (int i=j;i<groups;i+=256) {
        int id=w[i].id;
        if (w[i].value>=top[0]-gap && unsigned(id)<vocab)
            atomicOr(mask+id/32,1u<<(id%32));
    }
}

extern "C" __global__ void compact_ids(const unsigned *mask,int *ids,int *count) {
    // A single block computes the rank of each 19-word stripe.
    constexpr int stripe=(vocab/32+255)/256;
    __shared__ int offsets[256];
    int j=threadIdx.x,start=j*stripe,end=min(start+stripe,vocab/32);
    int size=0;
    for (int i=start;i<end;i++) size+=__popc(mask[i]);
    offsets[j]=size;
    __syncthreads();
    for (int delta=1;delta<256;delta*=2) {
        int prior=j>=delta?offsets[j-delta]:0;
        __syncthreads();
        offsets[j]+=prior;
        __syncthreads();
    }
    int pos=offsets[j]-size;
    for (int i=start;i<end;i++)
        for (unsigned word=mask[i];word;word&=word-1)
            ids[pos++]=32*i+__ffs(word)-1;
    __syncthreads();
    int n=offsets[255],padded=(n+15)&~15;
    if (j+n<padded) ids[n+j]=ids[n-1];
    if (!j) *count=padded;
}

extern "C" __global__ void map_choices(int *state,const int *ids,int count) {
    int i=threadIdx.x+blockIdx.x*32;
    int at=state[i];
    state[i]=unsigned(at)<unsigned(count)?ids[at]:-1;
}
