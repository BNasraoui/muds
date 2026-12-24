// Offline capture only. Run the ordinary planner, then inspect its mapped
// scores and packed Q8 activations before verification reuses the buffers.
#include <fstream>
#include <numeric>

struct CollectDraft: FlashDraft {
    std::ofstream features;
    CollectDraft(Micro &target,const char *path):FlashDraft(target,path) {
        auto file=std::getenv("HIDDEN");
        if (!file || !carry || !soft_fan || block!=16 || wide.width!=15)
            throw std::runtime_error("Capture requires HIDDEN and 16-position soft fan");
        features.exceptions(std::ios::failbit|std::ios::badbit);
        features.open(file,std::ios::binary);
    }

    void propose(const llama_vocab *vocab,Tokens &proposed,int guesses) {
        FlashDraft::propose(vocab,proposed,guesses);
        int rows;
        cuda_check(cuMemcpyDtoH(&rows,size,4));
        int n=std::min({6,context_len-length-1,guesses});
        if (rows<32 || rows>vocab_size || n<1) throw std::runtime_error("Invalid capture dimensions");
        Tokens ids(rows),order(rows);
        Vector scores(n*rows);
        cuda_check(cuMemcpyDtoH(ids.data(),index,rows*4));
        cuda_check(cuMemcpyDtoH(scores.data(),g.scores,scores.size()*4));
        // Quant in gpu/kernels.cu has FF/32 groups; RMS uses the first 128.
        struct Q {float d[384]; signed char a[8][384][4]; int sum[384];};
        static_assert(sizeof(Q)==15360);
        std::vector<Q> data(n);
        cuda_check(cuMemcpyDtoH(data.data(),g.quant,n*sizeof(Q)));
        std::iota(order.begin(),order.end(),0);
        Json result=Json::array();
        for (int t=0;t<n;t++) {
            auto s=scores.data()+t*rows;
            std::partial_sort(order.begin(),order.begin()+32,order.end(),[&](int a,int b){
                return s[a]!=s[b]?s[a]>s[b]:a<b;
            });
            Json row=Json::array();
            for (int j=0;j<32;j++) row.push_back({ids[order[j]],s[order[j]]});
            result.push_back(row);
            float hidden[4096];
            for (int b=0;b<128;b++) for (int j=0;j<32;j++)
                hidden[b*32+j]=data[t].d[b]*data[t].a[j/4][b][j%4];
            features.write(reinterpret_cast<char *>(hidden),sizeof(hidden));
        }
        std::cerr<<Json{{"length",length},{"scores",result}}.dump()<<"\n";
    }
};
