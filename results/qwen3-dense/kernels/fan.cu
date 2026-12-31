// Extra draft choices for the first four positions. The regular selector
// has already written first and second row indices. Return mapped IDs,
// ignoring repeated rows introduced by padding the compact vocabulary.
extern "C" __global__ void extra_choices(const float *scores,int *state,const int *ids,int rows) {
    int p=blockIdx.x,j=threadIdx.x;
    scores+=p*rows;
    int first=state[p],second=state[p+32];
    __shared__ float values[256];
    __shared__ int indices[256];
    int previous=-1;
    for (int rank=0;rank<2;rank++) {
        int row=-1;
        float value=-3.4028234e38f;
        for (int i=j;i<rows;i+=256) {
            int id=ids[i];
            if (id!=ids[first] && id!=ids[second] && id!=previous && scores[i]>value) {
                row=i;
                value=scores[i];
            }
        }
        values[j]=value;
        indices[j]=row;
        for (int stride=128;stride;stride/=2) {
            __syncthreads();
            if (j<stride) {
                int k=j+stride;
                if (values[k]>values[j] || (values[k]==values[j] && indices[k]<indices[j])) {
                    values[j]=values[k];
                    indices[j]=indices[k];
                }
            }
        }
        __syncthreads();
        previous=indices[0]<0?-1:ids[indices[0]];
        if (!j) {
            state[48+rank*4+p]=previous;
            state[56+rank*4+p]=__float_as_int(scores[first]-values[0]);
        }
        __syncthreads();
    }
}
