#define main micro_cli_main
#include "main.cpp"
#undef main
#include "wide.hpp"

// Two paths must see exactly their own prefix and absolute positions.
// Read every logit, then continue after the alternate suffix wins.
int main(int argc,char **argv) try {
    if (argc!=2) return 2;
    wide.configure();
    wide.tree=8;
    Micro g(argv[1]);
    wide.init_target(g);
    if (std::getenv("SHARED_TAIL")) {
        if (!wide.shared_tail) throw std::runtime_error("Missing shared tail");
        for (int n=1;n<=32;n++) {
            int expected=n<=5?n:n<=8?8:n<=10?10:n<=12?12:16;
            if (wide.panel_width(n)!=expected) throw std::runtime_error("Wrong tail dispatch");
        }
    }
    std::size_t checked=0;
    for (auto [depth,split,primary,side]:{std::tuple{7,1,2,1},{123,3,7,4},{254,5,8,2},
                                         {370,2,11,3},{496,5,12,4},{511,4,9,5},{1007,1,8,7}
#ifdef MICRO_LONG
                                         ,{1021,3,8,4},{2033,1,8,7},{29,2,4,2},{43,1,4,3},
                                          {68,1,5,3},{101,2,9,4},{119,3,9,5}
#endif
                                         }) {
#ifdef MICRO_LONG
        static_assert(context_len==2048);
#endif
        g.rewind(0);
        verify_span(g,Tokens(depth,42),1);
        Tokens first,second;
        for (int i=0;i<primary;i++) first.push_back(27+17*i);
        second.assign(first.begin(),first.begin()+split);
        for (int i=0;i<side;i++) second.push_back(432+i*13);
        auto run=[&](const Tokens &seq) {
            verify_span(g,seq,seq.size());
            Vector scores(seq.size()*vocab_size);
            cuda_check(cuMemcpyDtoH(scores.data(),g.scores,scores.size()*4));
            return scores;
        };
        Vector expected=run(first);
        g.rewind(depth);
        auto alt=run(second);
        expected.insert(expected.end(),alt.begin()+split*vocab_size,alt.end());
        auto next=run({33,34});
        g.rewind(depth);
        first.insert(first.end(),second.begin()+split,second.end());
        wide.fork_at=split;
        wide.primary=primary;
        auto output=run(first);
        wide.primary=0;
        if (output!=expected) throw std::runtime_error("Fork logits differ");
        compact_path(g,depth+primary,depth+split,side);
        g.rewind(depth+split+side);
        if (run({33,34})!=next) throw std::runtime_error("KV compaction changed continuation");
        checked+=expected.size()+next.size();
        if (wide.paths && depth<=496) for (int count:{2,3,4}) {
            // Compare every sibling and a continuation of the last one.
            bool fan=count==4; // three siblings at the same split
            g.rewind(depth);
            Tokens seq{51,52,53,54,55,56,57,58};
            if (count==2) seq.pop_back();
            expected=run(seq);
            int m=seq.size(),metadata=0,dst=0,src=0,k=0;
            for (int i=0;i<(fan?3:count);i++) {
                int s=fan || i==0?1:i==1?3:6;
                src=seq.size();
                dst=s;
                if (i) metadata|=(src|(s<<8))<<(16*(i-1));
                k=count==2?(i?3:1):(i?2:4);
                Tokens alt(seq.begin(),seq.begin()+s);
                for (int j=0;j<k;j++) alt.push_back(77+s*7+j+(fan?i*100:0));
                g.rewind(depth);
                auto scores=run(alt);
                expected.insert(expected.end(),scores.begin()+s*vocab_size,scores.end());
                seq.insert(seq.end(),alt.begin()+s,alt.end());
            }
            next=run({19,20});
            g.rewind(depth);
            wide.primary=m;
            wide.fork_at=1;
            wide.siblings=metadata;
            output=run(seq);
            wide.primary=wide.siblings=0;
            if (expected!=output) throw std::runtime_error("Sibling logits differ");
            compact_path(g,depth+src,depth+dst,k);
            g.rewind(depth+dst+k);
            if (run({19,20})!=next) throw std::runtime_error("Sibling continuation differs");
            checked+=expected.size()+next.size();
        }
    }
    std::cout<<checked<<" identical logits across paths and continuation\n";
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
