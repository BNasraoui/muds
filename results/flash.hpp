// Block proposal model following z-lab/Qwen3-8B-DFlash-b16. It reads
// verified target activations, never saved answers. Its KV and the
// original target's KV are disjoint.
#include <cstring>
#include "policy.hpp"
#include "lexicon.hpp"

struct FlashDraft {
    Micro &g;
    CUmodule module{};
    CUfunction feature,attention,select,head,small,mat[17][2]{};
    CUdeviceptr keys,values,ctx_norm,norm,packed,index;
    Tokens base_ids,active;
    Tokens lexicon;
    float carry=0;
    CUmodule carry_module{};
    CUfunction collect{},compact_ids{},map_choices{};
    CUmodule fan_module{};
    CUfunction extra_choices{};
    bool soft_fan=std::getenv("SOFT_FAN")!=nullptr;
    FanHistory history;
    int soft_rounds=0;
    CUdeviceptr mask{},size{};
    long long draft_rows=0,draft_positions=0;
    bool shuffle=std::getenv("SHUFFLE")!=nullptr;
    CUmodule shuffle_module{};
    CUfunction scatter{},shuffled[2][2]{};
    CUmodule panel_module{};
    CUfunction staged[2][2]{};
    CUmodule half_module{};
    CUfunction half_panel[2][2]{},scatter8{};
    bool context_panel=std::getenv("CONTEXT_PANEL")!=nullptr;
    bool mapped_panel=std::getenv("MAPPED_PANEL")!=nullptr;
    CUmodule mapped_module{};
    CUfunction mapped[2]{},map_pack[2]{};
    CUmodule context_module{};
    CUfunction context_input{},context_fc{},context_kv{};
    bool trace=std::getenv("TRACE_FLASH")!=nullptr;
    bool trim=std::getenv("TRIM")!=nullptr;
    int block=16;
    bool causal=false;
    float policy=0;
    bool reprice=std::getenv("REPRICE")!=nullptr;
    bool adaptive_verify=std::getenv("ADAPT_VERIFY")!=nullptr;
    VerifyBudget budget;
    int narrow_rounds=0,solo_rounds=0;
    CUdeviceptr tiny_head=0;
    Matrix fc;
    struct Layer {
        CUdeviceptr pre,qk,post;
        Matrix qkv,out,up,down;
    } layers[5];
    int length=0;
    explicit FlashDraft(Micro &engine,const char *path):g(engine) {
        if (auto p=std::getenv("BLOCK")) block=std::clamp(std::stoi(p),2,16);
        if (auto p=std::getenv("POLICY")) policy=std::stof(p);
        if (adaptive_verify && (policy<=0 || wide.tree!=16 || wide.width!=15 || block!=16))
            throw std::runtime_error("ADAPT_VERIFY requires POLICY>0 TREE=16 WIDTH=15 BLOCK=16");
        if (reprice && (!wide.aligned || policy<=0))
            throw std::runtime_error("REPRICE requires PANEL and a positive POLICY");
        if (auto p=std::getenv("CARRY")) carry=std::stof(p);
        if (auto p=std::getenv("LEXICON")) {
            MappedFile ids;
            ids.open("out/stdlib.ids");
            int n=std::stoi(p);
            if (!wide.shortlist || n<1 || n>vocab_size || size_t(n)*4>ids.size)
                throw std::runtime_error("Invalid LEXICON size or SHORT=0");
            lexicon.resize(n);
            std::memcpy(lexicon.data(),ids.data,n*4);
            check_ids(lexicon,vocab_size);
        }
        if (!std::isfinite(carry) || carry<0 || (carry && !wide.shortlist))
            throw std::runtime_error("CARRY requires a positive gap and SHORT");
        if (std::getenv("FAN")) {
            if (!carry || !wide.paths || policy<=0 || wide.tree!=16 || adaptive_verify)
                throw std::runtime_error("FAN requires CARRY, PATHS, POLICY>0 and fixed TREE=16");
            cuda_check(cuModuleLoad(&fan_module,"out/fan.cubin"));
            cuda_check(cuModuleGetFunction(&extra_choices,fan_module,"extra_choices"));
        }
        if (soft_fan && (!extra_choices || policy!=.8f))
            throw std::runtime_error("SOFT_FAN requires FAN and POLICY=0.8");
        MappedFile file;
        file.open(path);
        auto src=static_cast<const char *>(file.data);
        if (file.size<8 || std::memcmp(src,"DFQ",3) || (src[3]!='4' && src[3]!='8') ||
            (src[4]!='B' && src[4]!='C') || std::memcmp(src+5,"16\n",3))
            throw std::runtime_error("Wrong DFlash model");
        bool compact=src[3]=='4';
        causal=src[4]=='C';
        size_t pos=8;
        auto take=[&](size_t bytes) {
            if (pos+bytes>file.size) throw std::runtime_error("Truncated DFlash weights");
            auto p=g.alloc(bytes,src+pos);
            pos+=bytes;
            return p;
        };
        auto matrix=[&](int rows,int cols,bool shrink=false) {
            int divisor=compact && shrink?2:1;
            return Matrix{take(rows*cols/16),take(rows*cols/divisor),rows,cols/32,8/divisor};
        };
        ctx_norm=take(4096*4);
        norm=take(4096*4);
        fc=matrix(4096,20480);
        for (auto &l:layers) {
            l.pre=take(4096*4);
            l.qk=take(256*4);
            l.post=take(4096*4);
            l.qkv=matrix(6144,4096);
            l.out=matrix(4096,4096,true);
            l.up=matrix(24576,4096,true);
            l.down=matrix(4096,12288,true);
        }
        if (pos!=file.size) throw std::runtime_error("Extra DFlash weights");
        keys=g.alloc(5*g.layer_bytes);
        values=g.alloc(5*g.layer_bytes);
        packed=g.alloc(64*640*36);
        index=g.alloc(vocab_size*4);
        if (context_panel) {
            if (!shuffle || !(wide.panels&2)) throw std::runtime_error("CONTEXT_PANEL requires staged draft");
            cuda_check(cuModuleLoad(&context_module,CACHE_MODULE("context")));
            cuda_check(cuModuleGetFunction(&context_input,context_module,"context_input"));
            cuda_check(cuModuleGetFunction(&context_fc,context_module,"context_fc"));
            cuda_check(cuModuleGetFunction(&context_kv,context_module,"context_kv"));
        }
        if (std::getenv("DRAFT8")) {
            if (!shuffle || !(wide.panels&2)) throw std::runtime_error("DRAFT8 requires staged draft");
            cuda_check(cuModuleLoad(&half_module,"out/draft8.cubin"));
            cuda_check(cuModuleGetFunction(&scatter8,half_module,"scatter_8"));
        }
        if (shuffle) {
            if (wide.panels&2) {
                cuda_check(cuModuleLoad(&panel_module,"out/draft_panel.cubin"));
                for (int b:{128,384}) for (int q:{4,8}) {
                    auto name="draft_panel_"+std::to_string(b)+"_"+std::to_string(q);
                    cuda_check(cuModuleGetFunction(&staged[b==384][q==8],panel_module,name.c_str()));
                    if (half_module)
                        cuda_check(cuModuleGetFunction(&half_panel[b==384][q==8],half_module,name.c_str()));
                }
            }
            cuda_check(cuModuleLoad(&shuffle_module,"out/shuffle.cubin"));
            cuda_check(cuModuleGetFunction(&scatter,shuffle_module,"scatter_16"));
            for (int b:{128,384}) for (int q:{4,8}) {
                auto name="shuffled_"+std::to_string(b)+"_"+std::to_string(q);
                cuda_check(cuModuleGetFunction(&shuffled[b==384][q==8],shuffle_module,name.c_str()));
            }
        }
        if (carry) {
            cuda_check(cuModuleLoad(&carry_module,"out/carry.cubin"));
            cuda_check(cuModuleGetFunction(&collect,carry_module,"collect"));
            cuda_check(cuModuleGetFunction(&compact_ids,carry_module,"compact_ids"));
            cuda_check(cuModuleGetFunction(&map_choices,carry_module,"map_choices"));
            mask=g.alloc(vocab_size/8);
            size=g.alloc(4);
        }
        feature_buffer=g.alloc(5ull*context_len*4096*4);
        cuda_check(cuModuleLoad(&module,CACHE_MODULE("flash3")));
        auto get=[&](std::string name) {
            CUfunction fn;
            cuda_check(cuModuleGetFunction(&fn,module,name.c_str()));
            return fn;
        };
        feature=get("features");
        // A causal mask block uses the target's attention arithmetic with
        // the draft's own KV. At 2K or less the 2K sliding window is full.
        attention=causal?wide.attn[0][1]:get("block_2");
        if (!attention) throw std::runtime_error("Causal draft requires paired attention");
        select=get("draft_select");
        head=get("propose_head");
        if (std::getenv("HEAD4") && wide.shortlist) {
            int groups=vocab_size*128;
            tiny_head=g.alloc(groups*16);
            g.launch(get("draft_head4"),groups/128,1,128,g.weights.back().words,tiny_head);
            cuda_check(g.status);
            cuda_check(cuStreamSynchronize(g.stream));
            head=get("propose_small");
        }
        small=get("compact");
        if (mapped_panel) {
            if (tiny_head || !wide.shortlist) throw std::runtime_error("Mapped panel requires a Q6 shortlist");
            cuda_check(cuModuleLoad(&mapped_module,"out/vocab.cubin"));
            for (int i:{0,1}) {
                cuda_check(cuModuleGetFunction(&mapped[i],mapped_module,i?"mapped_16":"mapped_8"));
                cuda_check(cuModuleGetFunction(&map_pack[i],mapped_module,i?"scatter_16":"scatter_8"));
            }
        }
        for (int t : {2,4,8,16}) for (int f : {0,1})
            mat[t][f]=get("mat_"+std::to_string(t)+"_"+std::to_string(f));
    }
    void candidates(const llama_vocab *vocab,Input input) {
        draft_rows=draft_positions=0;
        budget={};
        history={};
        soft_rounds=0;
        narrow_rounds=solo_rounds=0;
        if (!wide.shortlist) return;
        if (base_ids.empty()) {
            for (int i=0;i<wide.shortlist;i++) base_ids.push_back(i);
            base_ids.insert(base_ids.end(),lexicon.begin(),lexicon.end());
            for (int i=vocab_size-1024;i<vocab_size;i++) base_ids.push_back(i);
            auto syntax=tokenize(vocab,"```python\n```\n    \n        \n            \n",0);
            base_ids.insert(base_ids.end(),syntax.begin(),syntax.end());
        }
        active=base_ids;
        active.insert(active.end(),input.begin(),input.end());
        if (carry) {
            std::vector<unsigned> bits(vocab_size/32);
            for (int id:active) bits[id/32]|=1u<<(id%32);
            cuda_check(cuMemcpyHtoD(mask,bits.data(),vocab_size/8));
            return;
        }
        // Only the extra tokens can be out of order. The first N IDs
        // already form a complete sorted set.
        auto start=active.begin()+wide.shortlist;
        std::sort(start,active.end());
        start=active.erase(start,std::lower_bound(start,active.end(),wide.shortlist));
        active.erase(std::unique(start,active.end()),active.end());
        while (active.size()%16) active.push_back(active.back());
        cuda_check(cuMemcpyHtoD(index,active.data(),active.size()*4));
    }
    void rewind(int n) {
        if (n<0 || n>length) throw std::runtime_error("Invalid feature prefix");
        length=n;
    }
    void project(const Matrix &m,int n,CUdeviceptr dst,int skip=0) {
        bool input=m.blocks==640;
        int t=m.bits==4?16:n<=2?2:n<=4?4:n<=8?8:16;
        int offset=skip*m.blocks;
        bool use8=half_module && n<=8;
        if (shuffle && !input && !skip && (use8 || t==16)) {
            g.launch(use8?scatter8:scatter,m.blocks/128,n,128,g.quant,wide.temp,m.blocks);
            auto fn=(use8?half_panel:wide.panels&2?staged:shuffled)[m.blocks==384][m.bits==8];
            return g.launch(fn,(n+15)/16,m.rows/16,128,
                            m.scales,m.words,wide.temp,dst,m.blocks,m.rows,m.rows,n);
        }
        g.launch(m.bits==4?small:mat[t][input],(n+t-1)/t,(m.rows-skip)/16,128,
                 m.scales+offset*2,m.words+offset*16,input?packed:g.quant,dst,
                 m.blocks,m.rows*m.blocks,m.rows,n);
    }
    void rotate(int layer,int n) {
        g.launch(g.rotate,40,n,64,g.state,g.scratch,layers[layer].qk,g.phase,
                 keys+layer*g.layer_bytes,values+layer*g.layer_bytes);
    }
    void context() {
        while (length<g.length) {
            int n=std::min(batch,g.length-length);
            cuda_check(cuMemcpyHtoD(g.state,&length,4));
            bool tiled=context_panel && n>8;
            g.launch(tiled?context_input:feature,80,n,256,feature_buffer,packed,length);
            if (tiled) g.launch(context_fc,(n+15)/16,256,128,fc.scales,fc.words,packed,g.x,640,4096,4096,n);
            else project(fc,n,g.x);
            g.launch(g.rms,n,1,256,g.x,CUdeviceptr(0),ctx_norm,g.quant,0);
            if (tiled) g.launch(scatter,1,n,128,g.quant,wide.temp,128);
            for (int i=0;i<5;i++) {
                auto &m=layers[i].qkv;
                if (tiled) {
                    constexpr int skip=4096*128;
                    g.launch(staged[0][1],(n+15)/16,128,128,m.scales+skip*2,m.words+skip*16,
                             wide.temp,g.scratch+4096*4,128,m.rows,m.rows,n);
                } else project(m,n,g.scratch+4096*4,4096);
                if (context_panel)
                    g.launch(context_kv,8,n,64,g.state,g.scratch,layers[i].qk,g.phase,
                             keys+i*g.layer_bytes,values+i*g.layer_bytes);
                else rotate(i,n);
            }
            cuda_check(g.status);
            length+=n;
        }
        cuda_check(cuStreamSynchronize(g.stream));
    }
    void score_rows(int rows,int n) {
        auto &m=g.weights.back();
        if (mapped_panel) {
            int i=n>8;
            g.launch(map_pack[i],1,n,128,g.quant,wide.temp,m.blocks);
            g.launch(mapped[i],1,rows/16,128,m.scales,m.words,wide.temp,g.scores,index,rows,n);
        } else g.launch(head,rows/16,(n+7)/8,128,m.scales,tiny_head?tiny_head:m.words,
                        g.quant,g.scores,index,rows,n);
    }
    void forward_block(int count,int anchor,int n) {
        int state[17]={length,anchor};
        std::fill(state+2,state+17,151669);
        cuda_check(cuMemcpyHtoD(g.state,state,sizeof(state)));
        g.launch(g.embed,16,count,256,g.state,g.embedding.scales,g.embedding.words,g.x);
        for (int i=0;i<5;i++) {
            auto &l=layers[i];
            g.launch(g.rms,count,1,256,g.x,i?g.residual:CUdeviceptr(0),l.pre,g.quant,0);
            project(l.qkv,count,g.scratch);
            rotate(i,count);
            g.launch(attention,32,(count+1)/2,256,g.state,g.scratch,
                     keys+i*g.layer_bytes,values+i*g.layer_bytes,g.quant,0,count);
            project(l.out,count,g.residual);
            g.launch(g.rms,count,1,256,g.x,g.residual,l.post,g.quant,0);
            project(l.up,count,g.scratch);
            g.launch(g.swiglu,48,count,256,g.scratch,g.quant);
            project(l.down,count,g.residual);
        }
        g.launch(g.rms,n,1,256,g.x,g.residual+4096*4,norm,g.quant,1);
    }
    void propose(const llama_vocab *vocab,Tokens &proposed,int guesses) {
        int tree=wide.tree;
        if (adaptive_verify) {
            tree=budget.positions();
            if (tree==1) {
                ++solo_rounds;
                return;
            }
            narrow_rounds+=tree==8;
            guesses=std::min(guesses,tree-1);
        }
        if (carry) {
            // The last target pass left one winner per 256 vocabulary
            // entries in choices. No new projections or target selection.
            g.launch(collect,g.count-g.first,1,256,g.choices,mask,carry);
            g.launch(compact_ids,1,1,256,mask,index,size);
        }
        context();
        int count=std::min(block,context_len-length);
        if (count<2) return;
        int n=std::min(guesses,count-1);
        forward_block(count,proposed[0],n);
        int rows=active.empty()?vocab_size:int(active.size());
        if (carry) {
            cuda_check(cuMemcpyDtoH(&rows,size,4));
            if (rows<=0 || rows>vocab_size || rows%16)
                throw std::runtime_error("Invalid compact vocabulary");
        }
        draft_rows+=rows*((n+7)/8*8);
        draft_positions+=(n+7)/8*8;
        if (active.empty()) g.project8(g.weights.back(),n,vocab_size,g.scores);
        else score_rows(rows,n);
        g.launch(select,n,1,256,g.scores,g.state,rows);
        bool fan=extra_choices && length+wide.tree<=512;
        if (fan) g.launch(extra_choices,std::min(n,4),1,256,g.scores,g.state,index,rows);
        if (carry) g.launch(map_choices,2,1,n,g.state,index,rows);
        cuda_check(g.status);
        struct Output {
            int ids[16]; float gaps[16]; int runner[16];
            int extra[2][4]; float margins[2][4];
        } output;
        static_assert(sizeof(Output)<=(batch+1)*4);
        cuda_check(cuMemcpyDtoH(&output,g.state,fan?sizeof(output):offsetof(Output,extra)));
        if (trace) {
            std::cerr<<length;
            for (int i=0;i<n;i++) {
                auto map=[&](int x){ return carry || active.empty()?x:active.at(x); };
                std::cerr<<' '<<map(output.ids[i])<<':'<<map(output.runner[i])<<':'<<output.gaps[i];
            }
            std::cerr<<'\n';
        }
        int limit=carry?vocab_size:rows;
        for (int i=0;i<n;i++) {
            if (output.ids[i]<0 || output.ids[i]>=limit || !std::isfinite(output.gaps[i]) ||
                output.runner[i]<0 || output.runner[i]>=limit)
                throw std::runtime_error("Invalid parallel draft");
            if (!carry && !active.empty()) {
                output.ids[i]=active[output.ids[i]];
                output.runner[i]=active[output.runner[i]];
            }
            if (policy>0 && llama_vocab_is_eog(vocab,output.ids[i])) {
                n=i;
                break;
            }
        }
        if (policy>0) {
            if (wide.paths && length+wide.tree<=512) {
                Fan plan;
                if (fan) {
                    bool soften=soft_fan && history.uncertain();
                    soft_rounds+=soften;
                    plan=choose_fan(output.gaps,output.margins,n,tree,soften?1.2f:policy,wide.paths);
                } else {
                    auto paths=choose_paths(output.gaps,n,tree,context_len-length,policy,wide.paths);
                    plan.main=paths.main;
                    for (int s=1;s<plan.main;s++) if (paths.length[s]) {
                        plan.split[plan.count]=s;
                        plan.rank[plan.count]=2;
                        plan.length[plan.count++]=paths.length[s];
                    }
                }
                proposed.insert(proposed.end(),output.ids,output.ids+plan.main-1);
                int count=0;
                for (int i=0;i<plan.count;i++) {
                    int s=plan.split[i],k=plan.length[i],rank=plan.rank[i];
                    int id=rank==2?output.runner[s-1]:output.extra[rank-3][s-1];
                    if (id<0 || id>=vocab_size) throw std::runtime_error("Invalid alternate ID");
                    if (llama_vocab_is_eog(vocab,id) || id==proposed[s]) continue;
                    if (!count) {
                        wide.primary=plan.main;
                        wide.fork_at=s;
                    } else wide.siblings|=(int(proposed.size())|(s<<8))<<(16*(count-1));
                    ++count;
                    proposed.push_back(id);
                    for (int j=1;j<k;j++) proposed.push_back(proposed[s+j]);
                }
                return;
            }
            auto plan=choose_span(output.gaps,n,tree,context_len-length,policy,reprice);
            proposed.insert(proposed.end(),output.ids,output.ids+plan.main-1);
            if (plan.side) {
                int second=output.runner[plan.split-1];
                if (llama_vocab_is_eog(vocab,second) || second==proposed[plan.split]) return;
                wide.primary=plan.main;
                wide.fork_at=plan.split;
                proposed.push_back(second);
                for (int i=1;i<plan.side;i++) proposed.push_back(proposed[plan.split+i]);
            }
            return;
        }
        int split=0,runner=0;
        for (int i=0;i<n;i++) {
            int id=output.ids[i];
            if (trim && llama_vocab_is_eog(vocab,id)) break;
            proposed.push_back(id);
            if (llama_vocab_is_eog(vocab,id)) break;
            if (output.gaps[i]<wide.threshold) {
                if (split || wide.tree<i+2) break;
                split=i+1;
                runner=output.runner[i];
                if (llama_vocab_is_eog(vocab,runner) || runner==id) {
                    split=0;
                    break;
                }
            }
            if (split && int(proposed.size())>=split+1+(wide.tree-split)/2) break;
        }
        if (split) {
            int primary=proposed.size();
            int extra=std::min({primary-split,wide.tree-primary,context_len-length-primary});
            if (extra>0) {
                wide.primary=primary;
                wide.fork_at=split;
                proposed.push_back(runner);
                for (int i=1;i<extra;i++) proposed.push_back(proposed[split+i]);
            }
        }
    }
};
using Experiment=Verified<FlashDraft>;
