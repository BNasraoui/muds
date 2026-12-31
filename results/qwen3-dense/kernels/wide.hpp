// Standalone experiment. Blood still runs every target layer and the
// original Q6_K vocabulary head. Only the draft may use a reduced shortlist.
#include "context.hpp"
static_assert(cache_positions==context_len);
constexpr int verify_limit=32;
static CUdeviceptr feature_buffer;
static struct Wide {
    CUmodule mod{};
    CUfunction pack{},tile[17]{},group[2][17]{};
    CUdeviceptr temp{};
    int output_count=0;
    int width=11,shortlist=98304;
    float threshold=1.5f;
    int copy=1;
    bool grouped=false,tuned=false;
    CUmodule tuned_module{};
    bool tail=false;
    int live=0;
    CUmodule bias_mod{};
    CUfunction fast_verify[2][17]{};
    bool simt=false;
    bool stage=false;
    CUmodule stage_module{};
    CUfunction panel[2][2]{};
    bool aligned=false;
    int panels=0;
    CUmodule occupy_module{},fork_module{};
    CUfunction prefill_panel{},short_fork{};
    CUmodule long_module{};
    CUfunction long_tile{},long_fork{};
    bool fuse=false;
    CUmodule fused_module{};
    CUfunction panel_rms{},panel_gate{};
    CUmodule aligned_module{},narrow_module{};
    CUmodule shared_tail{};
    CUfunction aligned_pack[17]{},aligned_tile[2][17]{};
    CUmodule butterfly_mod{},head_mod{},short_mod{};
    CUfunction scatter{},butter[2][2]{},head[17]{},early{},late{};
    bool vocab=false;
    CUmodule vocab_module{};
    CUfunction vocab_pack[2]{},vocab_head[2]{};
    int compress=0;
    CUmodule draft_mod{};
    CUmodule attn_mod[2]{};
    CUfunction attn[2][2]{};
    bool reuse_kv=true;
    int tree=0,primary=0,fork_at=0;
    int paths=0,siblings=0;
    CUmodule sibling_module{};
    CUfunction sibling_rotate{},sibling_attention{};
    // First sibling uses primary/fork_at. Each extra pair of bytes
    // describes the next physical start and its logical split.
    int start(int i) const {return i?(siblings>>(16*(i-1)))&255:primary;}
    int split(int i) const {return i?(siblings>>(16*(i-1)+8))&255:fork_at;}
    int end(int i,int n) const {return i<2 && start(i+1)?start(i+1):n;}
    CUmodule branch_mod{};
    CUfunction branch_rotate{},branch_attention{},branch_copy{};
    CUfunction small[3][4]{};
    std::vector<Matrix> bank;
    int panel_width(int n) const {
        if (shared_tail) {
            if (n>=6 && n<=8) return 8;
            if (n>=13) return 16;
        }
        return n<=8?n:std::min(16,(n+1)&~1);
    }
    void configure() {
        if (auto p=std::getenv("SHORT")) shortlist=std::clamp(std::stoi(p),0,vocab_size-1024)/8*8;
        if (auto p=std::getenv("COPY")) copy=std::stoi(p);
        if (auto p=std::getenv("DRAFT4")) compress=std::stoi(p);
        if (auto p=std::getenv("GROUP")) grouped=std::stoi(p);
        if (auto p=std::getenv("TUNED")) tuned=std::stoi(p);
        if (auto p=std::getenv("TAIL")) tail=std::stoi(p);
        if (auto p=std::getenv("SIMT")) simt=std::stoi(p);
        if (auto p=std::getenv("VOCAB")) vocab=std::stoi(p);
        if (vocab && !simt) throw std::runtime_error("VOCAB requires SIMT");
        if (auto p=std::getenv("STAGE")) stage=std::stoi(p);
        if (auto p=std::getenv("PANEL")) aligned=std::stoi(p);
        if (auto p=std::getenv("PANELS")) panels=std::stoi(p);
        if (panels && (!aligned || (panels&~7))) throw std::runtime_error("Use PANELS=1..7 with PANEL");
        if (auto p=std::getenv("FUSE")) fuse=std::stoi(p);
        if (fuse && !aligned) throw std::runtime_error("FUSE requires PANEL");
        if (std::getenv("SHARED_TAIL") && (!aligned || fuse))
            throw std::runtime_error("SHARED_TAIL requires PANEL without FUSE");
        if (aligned && (!simt || stage)) throw std::runtime_error("Use PANEL with SIMT and without STAGE");
        if (stage && !simt) throw std::runtime_error("STAGE requires SIMT");
        if (auto p=std::getenv("ATTN")) reuse_kv=std::stoi(p);
        if (auto p=std::getenv("TREE")) tree=std::clamp(std::stoi(p),0,16);
        if (auto p=std::getenv("PATHS")) paths=std::stoi(p);
        if (paths && (paths<1 || paths>3 || !tree)) throw std::runtime_error("Use PATHS=1..3 with TREE");
        if (std::getenv("LONG_TILE") && (context_len!=2048 || !simt))
            throw std::runtime_error("LONG_TILE requires the 2K SIMT server");
    }
    void init_draft(Micro &g) {
        cuda_check(cuModuleLoad(&draft_mod,"out/draft.cubin"));
        CUfunction shrink;
        cuda_check(cuModuleGetFunction(&shrink,draft_mod,"shrink"));
        for (int n : {1,2}) for (int k : {32,64,96}) {
            auto name="draft_"+std::to_string(n)+"_"+std::to_string(k);
            cuda_check(cuModuleGetFunction(&small[n][k/32],draft_mod,name.c_str()));
        }
        for (size_t slot=0;slot<g.weights.size();slot++) {
            auto &m=g.weights[slot];
            int plane=m.rows*m.blocks;
            bool head=slot+1==g.weights.size();
            if (!(compress & (head?2:1))) {
                bank.push_back({});
                continue;
            }
            Matrix q{g.alloc(2*plane),g.alloc(16*plane),m.rows,m.blocks,4};
            g.launch(shrink,plane/128,1,128,m.scales,m.words,q.scales,q.words,plane);
            bank.push_back(q);
        }
        cuda_check(g.status);
        cuda_check(cuStreamSynchronize(g.stream));
        cuda_check(cuGraphExecDestroy(g.decode));
        g.decode=nullptr;
        CUgraph graph=nullptr;
        cuda_check(cuStreamBeginCapture(g.stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        auto ok=micro_forward(reinterpret_cast<uintptr_t>(&g),1,g.shape.layers);
        cuda_check(cuStreamEndCapture(g.stream,&graph));
        cuda_check(g.status);
        if (!ok) throw std::runtime_error("Draft recapture failed");
        cuda_check(cuGraphInstantiate(&g.decode,graph,0));
        cuda_check(cuGraphDestroy(graph));
    }
    void align_target(Micro &target) {
        if (panels&1) {
            cuda_check(cuModuleLoad(&occupy_module,"out/occupy.cubin"));
            cuda_check(cuModuleGetFunction(&prefill_panel,occupy_module,"occupy_128_8_2_0"));
        }
        if (panels&4) {
            cuda_check(cuModuleLoad(&fork_module,CACHE_MODULE("short_fork")));
            cuda_check(cuModuleGetFunction(&short_fork,fork_module,"short_fork"));
        }
        if (fuse) {
            cuda_check(cuModuleLoad(&fused_module,"out/fused.cubin"));
            cuda_check(cuModuleGetFunction(&panel_rms,fused_module,"panel_rms"));
            cuda_check(cuModuleGetFunction(&panel_gate,fused_module,"panel_gate"));
        }
        cuda_check(cuModuleLoad(&aligned_module,"out/panel.cubin"));
        cuda_check(cuModuleLoad(&narrow_module,"out/narrow.cubin"));
        CUfunction convert;
        cuda_check(cuModuleGetFunction(&convert,aligned_module,"align_vec"));
        for (int t:{1,8,16}) {
            auto name="input_"+std::to_string(t);
            cuda_check(cuModuleGetFunction(&aligned_pack[t],aligned_module,name.c_str()));
        }
        for (int b:{128,384}) for (int t:{1,2,3,4,5,6,7,8,10,12,14,16}) {
            auto name=t==16?"panel_"+std::to_string(b)+"_4_4_4_3":
                            "narrow_"+std::to_string(t)+"_"+std::to_string(b)+"_0";
            cuda_check(cuModuleGetFunction(&aligned_tile[b==384][t],
                                          t==16?aligned_module:narrow_module,name.c_str()));
        }
        if (std::getenv("SHARED_TAIL")) {
            cuda_check(cuModuleLoad(&shared_tail,"out/shared_tail.cubin"));
            for (int b:{128,384}) {
                auto name="tail8_"+std::to_string(b);
                cuda_check(cuModuleGetFunction(&aligned_tile[b==384][8],shared_tail,name.c_str()));
            }
        }
        // The last QKV projection uses disjoint row slices. Keep its
        // planar addressing, and keep the full Q6_K output head intact.
        for (size_t slot=0;slot<target.weights.size();slot++) {
            auto m=target.weights[slot];
            if (m.bits!=5 || slot==140) continue;
            size_t groups=size_t(m.rows)*m.blocks;
            if (groups*20>target.layer_bytes*target.shape.layers)
                throw std::runtime_error("Insufficient panel packing scratch");
            target.launch(convert,groups/128,1,128,m.words,target.keys,int(groups));
            cuda_check(target.status);
            cuda_check(cuMemcpyDtoDAsync(m.words,target.keys,groups*20,target.stream));
        }
        cuda_check(cuStreamSynchronize(target.stream));
    }
    void init_target(Micro &target) {
        if (auto p=std::getenv("WIDTH")) width=std::clamp(std::stoi(p),1,verify_limit-1);
        if (auto p=std::getenv("GAP")) threshold=std::stof(p);
        cuda_check(cuModuleLoad(&mod,grouped?"out/grouped.cubin":"out/fast_tiles.cubin"));
        cuda_check(cuModuleGetFunction(&pack,mod,"repack"));
        if (grouped) {
            CUfunction rearrange;
            cuda_check(cuModuleGetFunction(&rearrange,mod,"group_bank"));
            for (int n : {1,2,3,4,5,6,7,8,10,12,14,16}) for (int j=0;j<2;j++) {
                auto name="grouped_"+std::to_string(n)+"_"+std::to_string(j?384:128);
                cuda_check(cuModuleGetFunction(&group[j][n],mod,name.c_str()));
            }
            // Repurpose the empty K cache for a single matrix at a time.
            for (auto m : target.weights) if (m.bits==5) {
                size_t plane=size_t(m.rows)*m.blocks;
                if (plane*20>target.layer_bytes*target.shape.layers)
                    throw std::runtime_error("Insufficient packing scratch");
                target.launch(rearrange,plane/128,1,128,m.words,target.keys,int(plane));
                cuda_check(target.status);
                cuda_check(cuMemcpyDtoDAsync(m.words,target.keys,plane*20,target.stream));
            }
            cuda_check(cuStreamSynchronize(target.stream));
        } else for (int n : {5,6,7,8,10,12,14,16}) {
            auto name=std::string(n<=8?"bias_4_":"vec_4_")+std::to_string(n);
            cuda_check(cuModuleGetFunction(&tile[n],mod,name.c_str()));
        }
        if (tuned) {
            if (grouped) throw std::runtime_error("Tuned kernels require the original bank");
            cuda_check(cuModuleLoad(&tuned_module,"out/tune.cubin"));
            for (int j : {0,1}) for (int n : {8,16}) {
                auto name="tune_"+std::to_string(n)+"_4_"+std::to_string(j?384:128)+
                          (n==8?"_4_1_1_1":"_3_0_0_1");
                cuda_check(cuModuleGetFunction(&group[j][n],tuned_module,name.c_str()));
            }
        }
        if (tail) {
            if (grouped) throw std::runtime_error("Tail kernels need original Q5 packing");
            cuda_check(cuModuleLoad(&bias_mod,"out/biased.cubin"));
            for (int j : {0,1}) for (int n : {8,12}) {
                auto name="biased_"+std::to_string(n)+"_4_"+std::to_string(j?384:128)+
                          (n==8 && !j?"_4_2":"_3_2");
                cuda_check(cuModuleGetFunction(&fast_verify[j][n],bias_mod,name.c_str()));
            }
        }
        if (simt) {
            if (vocab) {
                cuda_check(cuModuleLoad(&vocab_module,"out/vocab.cubin"));
                for (int i:{0,1}) {
                    cuda_check(cuModuleGetFunction(&vocab_pack[i],vocab_module,i?"scatter_16":"scatter_8"));
                    cuda_check(cuModuleGetFunction(&vocab_head[i],vocab_module,
                                                  i?"vocab_16_4_3_2_1":"vocab_8_4_3_1_1"));
                }
            }
            if (grouped || !reuse_kv) throw std::runtime_error("SIMT requires native banks and attention");
            cuda_check(cuModuleLoad(&butterfly_mod,"out/butter.cubin"));
            cuda_check(cuModuleLoad(&head_mod,"out/heads.cubin"));
            cuda_check(cuModuleLoad(&short_mod,CACHE_MODULE("short4096")));
            cuda_check(cuModuleGetFunction(&early,short_mod,"block_32"));
            cuda_check(cuModuleGetFunction(&late,short_mod,"block_24"));
            if (std::getenv("LONG_TILE")) {
                cuda_check(cuModuleLoad(&long_module,CACHE_MODULE("grouped")));
                cuda_check(cuModuleGetFunction(&long_tile,long_module,"block_44"));
                cuda_check(cuModuleGetFunction(&long_fork,long_module,"long_fork"));
            }
            cuda_check(cuModuleGetFunction(&scatter,butterfly_mod,"scatter_16"));
            for (int j : {0,1}) for (int k : {0,1}) {
                auto name="butter_16_4_"+std::to_string(j?384:128)+"_3_"+std::to_string(2*k);
                cuda_check(cuModuleGetFunction(&butter[j][k],butterfly_mod,name.c_str()));
            }
            cuda_check(cuModuleGetFunction(&head[12],head_mod,"head_12_3_0"));
            cuda_check(cuModuleGetFunction(&head[16],head_mod,"head_16_3_2"));
            if (stage) {
                cuda_check(cuModuleLoad(&stage_module,"out/stage.cubin"));
                for (int b:{128,384}) for (int single:{0,1}) {
                    auto suffix=single?(b==128?"_4_3":"_4_1"):"_8_0";
                    auto name="stage_16_"+std::to_string(b)+suffix;
                    cuda_check(cuModuleGetFunction(&panel[b==384][single],stage_module,name.c_str()));
                }
            }
        }
        temp=target.alloc(batch*15360);
        if (aligned) align_target(target);
        target.scores=target.alloc(verify_limit*vocab_size*4);
        target.choices=target.alloc(verify_limit*Micro::candidates*8);
        if (tree) {
            if (paths) {
                cuda_check(cuModuleLoad(&sibling_module,CACHE_MODULE("siblings")));
                cuda_check(cuModuleGetFunction(&sibling_rotate,sibling_module,"sibling_rotate"));
                cuda_check(cuModuleGetFunction(&sibling_attention,sibling_module,"sibling_attention"));
            }
            cuda_check(cuModuleLoad(&branch_mod,CACHE_MODULE("tree")));
            cuda_check(cuModuleGetFunction(&branch_rotate,branch_mod,"fork_rotate"));
            cuda_check(cuModuleGetFunction(&branch_attention,branch_mod,"fork_attention"));
            cuda_check(cuModuleGetFunction(&branch_copy,branch_mod,"compact_path_kernel"));
        }
        if (reuse_kv) for (int i : {0,1}) {
            cuda_check(cuModuleLoad(&attn_mod[i],i?CACHE_MODULE("attention1024"):CACHE_MODULE("attention4096")));
            cuda_check(cuModuleGetFunction(&attn[i][0],attn_mod[i],"block_1"));
            cuda_check(cuModuleGetFunction(&attn[i][1],attn_mod[i],"block_2"));
        }
    }
    void init(Micro &target,Micro &draft) {
        init_target(target);
        cuda_check(cuMemsetD32(draft.scores,0xff800000u,vocab_size));
        if (compress) init_draft(draft);
    }
} wide;

static int panel_shift(int n) {
    return n>=15?1:n==8?2:5;
}

extern "C" void __real_micro_rms(uint64_t,uint32_t,uint32_t);
extern "C" void __wrap_micro_rms(uint64_t handle,uint32_t slot,uint32_t add) {
    auto &g=*reinterpret_cast<Micro *>(handle);
    if (wide.fuse && g.verifying && slot<72 && slot!=70) {
        int index=g.shape.hidden+(slot/2)*g.shape.norm_stride()+(slot%2)*(g.shape.hidden+256);
        int n=g.count-g.first;
        g.launch(wide.panel_rms,n,1,256,g.x,add?g.residual:CUdeviceptr(0),
                 g.norm+index*4,wide.temp,g.first,panel_shift(n));
    } else __real_micro_rms(handle,slot,add);
    // RMS adds the preceding FFN residual in-place, before normalizing.
    if (feature_buffer && g.verifying && slot%16==4 && slot<=68 && g.status==CUDA_SUCCESS) {
        size_t off=(slot/16*context_len+g.length)*4096ull*4;
        g.status=cuMemcpyDtoDAsync(feature_buffer+off,g.x,g.count*4096*4,g.stream);
    }
}

extern "C" void __real_micro_swiglu(uint64_t);
extern "C" void __wrap_micro_swiglu(uint64_t handle) {
    auto &g=*reinterpret_cast<Micro *>(handle);
    if (!wide.fuse || !g.verifying) return __real_micro_swiglu(handle);
    int n=g.count-g.first;
    g.launch(wide.panel_gate,48,n,256,g.scratch,wide.temp,panel_shift(n));
}

[[maybe_unused]] static void compact_path(Micro &g,int src,int dst,int n) {
    if (dst+n>src || n<1 || src+n>g.length) throw std::runtime_error("Invalid KV relocation");
    g.launch(wide.branch_copy,36*8+5,1,128,g.keys,g.values,feature_buffer,src,dst,n);
    cuda_check(g.status);
}

extern "C" void __real_micro_rotate_cache(uint64_t,uint32_t);
extern "C" void __wrap_micro_rotate_cache(uint64_t handle,uint32_t layer) {
    if (!wide.primary) return __real_micro_rotate_cache(handle,layer);
    auto &g=*reinterpret_cast<Micro *>(handle);
    if (wide.siblings)
        return g.launch(wide.sibling_rotate,40,g.count,64,g.state,g.scratch,
                        g.norm+(2*g.shape.hidden+layer*g.shape.norm_stride())*4,
                        g.phase,g.keys+layer*g.layer_bytes,g.values+layer*g.layer_bytes,
                        wide.primary,wide.fork_at,wide.siblings);
    g.launch(wide.branch_rotate,40,g.count,64,g.state,g.scratch,
             g.norm+(2*g.shape.hidden+layer*g.shape.norm_stride())*4,
             g.phase,g.keys+layer*g.layer_bytes,g.values+layer*g.layer_bytes,
             wide.primary,wide.fork_at);
}

extern "C" void __real_micro_attend(uint64_t,uint32_t);
extern "C" void __wrap_micro_attend(uint64_t handle,uint32_t layer) {
    auto &g=*reinterpret_cast<Micro *>(handle);
    int n=g.count-g.first;
    if (wide.primary) {
        if (wide.siblings) {
            if (g.length+g.count>512) throw std::runtime_error("Sibling context overflow");
            int groups=(wide.primary+3)/4;
            for (int i=0;i<3 && wide.start(i);i++)
                groups+=(wide.end(i,n)-wide.start(i)+3)/4;
            return g.launch(wide.sibling_attention,32,groups,256,g.state,g.scratch,g.keys+layer*g.layer_bytes,
                            g.values+layer*g.layer_bytes,g.quant,n,wide.primary,wide.fork_at,wide.siblings);
        }
        auto tile=g.length+g.count<=512?wide.short_fork:wide.long_fork;
        if (tile) {
            int groups=(wide.primary+3)/4+(n-wide.primary+3)/4;
            return g.launch(tile,32,groups,256,g.state,g.scratch,g.keys+layer*g.layer_bytes,
                            g.values+layer*g.layer_bytes,g.quant,n,wide.primary,wide.fork_at);
        }
        int blocks=(wide.primary+1)/2+(n-wide.primary+1)/2;
        return g.launch(wide.branch_attention,32,blocks,256,g.state,g.scratch,g.keys+layer*g.layer_bytes,
                        g.values+layer*g.layer_bytes,g.quant,n,wide.primary,wide.fork_at);
    }
    bool pair=n>=4;
    auto fn=wide.attn[g.adaptive][pair];
    if (!fn) return __real_micro_attend(handle,layer);
    if (wide.simt && !g.adaptive && n>=4 && (g.length+g.count<=512 || wide.long_tile)) {
        int t=g.length+g.count<=96?2:4;
        auto tile=g.length+g.count>512?wide.long_tile:t==2?wide.early:wide.late;
        return g.launch(tile,32,(n+t-1)/t,256,g.state,g.scratch,
                        g.keys+layer*g.layer_bytes,g.values+layer*g.layer_bytes,g.quant,g.first,g.count);
    }
    g.launch(fn,g.shape.heads,pair?(n+1)/2:n,256,g.state,g.scratch,g.keys+layer*g.layer_bytes,
             g.values+layer*g.layer_bytes,g.quant,g.first,g.count);
}

extern "C" void __real_micro_project(uint64_t,uint32_t);
extern "C" void __wrap_micro_project(uint64_t handle,uint32_t slot) {
    auto &g=*reinterpret_cast<Micro *>(handle);
    const Matrix &m=g.weights[slot];
    const int n=g.count-g.first;
    if (wide.vocab_module && slot==144 && ((n>=5 && n<=8) || n>12)) {
        int i=n>8,t=i?16:8;
        g.launch(wide.vocab_pack[i],1,n,128,g.quant,wide.temp,m.blocks);
        g.launch(wide.vocab_head[i],(n+t-1)/t,m.rows/16,128,m.scales,m.words,wide.temp,g.scores,
                 m.blocks,m.rows,m.rows,n);
    } else if (wide.simt && slot==144 && n>8 && wide.head_mod) {
        int t=n<=12?12:16;
        g.launch(wide.pack,1,n,128,g.quant,wide.temp,m.blocks);
        g.launch(wide.head[t],(n+t-1)/t,m.rows/16,128,m.scales,m.words,wide.temp,g.scores,
                 m.blocks,m.rows,m.rows,n);
    } else if (g.adaptive && !wide.bank.empty() && n<=2 && wide.bank[slot].rows) {
        auto &q=wide.bank[slot];
        bool head=slot==4u*g.shape.layers;
        auto dst=head?g.scores:(slot%2?g.residual:g.scratch);
        auto project=[&](int start,int rows) {
            g.launch(wide.small[n][q.blocks/32],rows/8,1,256,q.scales+start*q.blocks*2,
                     q.words+start*q.blocks*16,g.quant,dst+start*4,q.rows);
        };
        if (head && wide.shortlist) {
            project(0,wide.shortlist);
            project(vocab_size-1024,1024);
        } else project(0,q.rows);
    } else if (g.adaptive && slot==4u*g.shape.layers && wide.shortlist) {
        // Draft-only. Keep common tokens plus special tokens. Missing words
        // can cause rejection but cannot change the target's selected ID.
        for (auto [start,rows] : {std::pair{0,wide.shortlist},std::pair{vocab_size-1024,1024}})
            g.launch(g.single,rows/8,1,256,m.scales+start*m.blocks*2,m.words+start*m.blocks*4,
                     g.quant,g.scores+start*4,m.blocks,m.rows,1);
    } else if (wide.aligned && wide.aligned_module && m.bits==5 && slot!=140) {
        int t=wide.panel_width(n);
        auto dst=slot%2?g.residual:g.scratch;
        if (!wide.fuse || slot%4==1)
            g.launch(wide.aligned_pack[t==8 || t==16?t:1],m.blocks/128,n,128,g.quant,wide.temp,m.blocks);
        if (wide.prefill_panel && m.blocks==128 && n>16)
            return g.launch(wide.prefill_panel,(n+15)/16,m.rows/32,256,
                            m.scales,m.words,wide.temp,dst,m.blocks,m.rows,m.rows,n);
        g.launch(wide.aligned_tile[m.blocks==384][t],(n+t-1)/t,m.rows/(t==1?8:16),128,
                 m.scales,m.words,wide.temp,dst,m.blocks,m.rows,m.rows,n);
    } else if (m.bits==5 && (n>=5 || wide.grouped || wide.tail) && wide.mod) {
        auto project=[&](int start,int count,int row,int rows) {
            auto dst=(slot%2?g.residual:g.scratch)+(start*m.rows+row)*4;
            auto scales=m.scales+row*m.blocks*2,words=m.words+row*m.blocks*4;
            auto input=g.quant+start*15360;
            if (count<=4 && !wide.grouped) {
                int r=count==1?2:count==4?8:4;
                return g.launch(g.projections[1][count],rows/(4*r),1,128,scales,words,
                                input,dst,m.blocks,m.rows,m.rows,count);
            }
            int t=count<=8?count:std::min(16,(count+1)&~1);
            if (wide.simt && t==16) {
                g.launch(wide.scatter,m.blocks/128,count,128,input,wide.temp,m.blocks);
                if (wide.stage) {
                    int threads=count<=16?128:256;
                    return g.launch(wide.panel[m.blocks==384][count<=16],(count+15)/16,
                                    rows/(threads/8),threads,scales,words,wide.temp,dst,m.blocks,m.rows,m.rows,count);
                }
                return g.launch(wide.butter[m.blocks==384][count<=16],(count+15)/16,rows/16,
                                128,scales,words,wide.temp,dst,m.blocks,m.rows,m.rows,count);
            }
            g.launch(wide.pack,m.blocks/128,count,128,input,wide.temp,m.blocks);
            auto fn=wide.fast_verify[m.blocks==384][t];
            if (!fn) fn=wide.group[m.blocks==384][t];
            if (!fn) fn=wide.tile[t];
            int threads=wide.grouped && count<=8?64:128;
            g.launch(fn,(count+t-1)/t,rows/((threads/32)*(t==1?2:4)),threads,scales,words,
                     wide.temp,dst,m.blocks,m.rows,m.rows,count);
        };
        if (wide.tail && slot==140 && wide.live<n) {
            // Maintain the full bank's word-plane and output pitches.
            project(0,n,4096,2048);
            if (wide.live) project(n-wide.live,wide.live,0,4096);
        } else project(0,n,0,m.rows);
    } else __real_micro_project(handle,slot);
}

extern "C" void __real_micro_last_token(uint64_t);
extern "C" void __wrap_micro_last_token(uint64_t handle) {
    auto &g=*reinterpret_cast<Micro *>(handle);
    if (g.verifying && wide.output_count) g.first=g.count-wide.output_count;
    else __real_micro_last_token(handle);
}

// Fuse the first proposal into prefill. A cache-only chunk must never
// straddle the first position for which a prediction is requested.
static Tokens verify_span(Micro &g,Input input,int outputs) {
    if (outputs<1 || outputs>verify_limit || outputs>int(input.size()) ||
        int(input.size())+g.length>context_len) throw std::runtime_error("Invalid verification span");
    wide.output_count=outputs;
    g.verifying=true;
    while (!input.empty()) {
        int left=input.size();
        g.count=left<=batch?left:std::min(batch,left-outputs);
        g.first=0;
        int state[batch+1]={g.length};
        std::copy_n(input.begin(),g.count,state+1);
        cuda_check(cuMemcpyHtoD(g.state,state,(1+g.count)*4));
        input=input.subspan(g.count);
        wide.live=input.empty()?outputs:0;
        if (!micro_forward(reinterpret_cast<uintptr_t>(&g),input.empty(),g.shape.layers))
            throw std::runtime_error("Wide forward failed");
        cuda_check(g.status);
        g.length+=g.count;
    }
    g.verifying=false;
    wide.output_count=0;
    Tokens ids(outputs);
    cuda_check(cuMemcpyDtoH(ids.data(),g.state+4,outputs*4));
    g.feedback=false;
    return ids;
}

// Copy a signature from a Python block, omitting the docstring. Only the
// incoming text is used; even the opening fence is a fallible proposal.
static Tokens signature(const llama_vocab *vocab,const std::string &text,int cap) {
    auto start=text.find("```python\n");
    if (start==std::string::npos) return {};
    start=text.find_first_not_of("\n \t",start+10);
    auto def=text.find("def ",start);
    auto end=text.find(":\n",def);
    if (end==std::string::npos || end-start>512) return {};
    auto ids=tokenize(vocab,"```python\n"+text.substr(start,end+2-start),0);
    ids.resize(std::min({int(ids.size()),verify_limit-1,cap-1}));
    return ids;
}

template<class Draft>
struct Verified {
    Micro &target;
    Draft &draft;
    const llama_vocab *vocab;
    Tokens &history,ids;
    DecodeStats stats;
    int cap,opening=0,proposals=0;
    long long draft_ns=0;
    Tokens signature_ids{};
    int copied=0;
    int forks=0,alternate=0,branches=0,secondary=0;
    bool commit(Input predictions,Input proposed) {
        if (predictions.size()!=proposed.size()+1) throw std::runtime_error("Bad verifier result");
        size_t k=0;
        while (k<proposed.size() && predictions[k]==proposed[k] && !llama_vocab_is_eog(vocab,predictions[k])) {
            ids.push_back(predictions[k]);
            history.push_back(predictions[k]);
            ++k;
        }
        stats.accepted+=k;
        stats.rejected+=proposed.size()-k;
        target.rewind(history.size());
        draft.rewind(std::min(target.length,draft.length));
        ids.push_back(predictions[k]);
        if (llama_vocab_is_eog(vocab,ids.back()) || int(ids.size())==cap) return false;
        history.push_back(ids.back());
        return true;
    }
    bool begin(size_t prefix,const std::string &prompt) {
        Tokens proposed=wide.copy ? signature(vocab,prompt,cap) : Tokens{};
        if (wide.copy>=2 && !proposed.empty()) {
            auto def=tokenize(vocab,"def",0);
            auto it=std::search(proposed.begin(),proposed.end(),def.begin(),def.end());
            if (it!=proposed.end()) signature_ids.assign(it,proposed.end());
            if (wide.copy==3) proposed.resize(std::min<size_t>(proposed.size(),3));
        }
        Tokens input(history.begin()+prefix,history.end());
        input.insert(input.end(),proposed.begin(),proposed.end());
        auto first=verify_span(target,input,1+proposed.size());
        bool more=commit(first,proposed);
        opening=stats.accepted;
        // The first draft prediction uses the verified suffix, avoiding a
        // redundant draft projection on the final prompt token.
        if (more) {
            if constexpr (std::is_same_v<Draft,Micro>) draft.predict(Input(history).subspan(draft.length));
            else draft.context();
        }
        return more;
    }
    void generate() {
        do {
            int guesses=std::min(wide.width,cap-int(ids.size())-1);
            Tokens proposed{ids.back()};
            auto before=Clock::now();
            auto extend=[&] {
                if (signature_ids.size()<3 || proposed.back()!=signature_ids[0]) return false;
                int k=std::min({int(signature_ids.size())-1,verify_limit-int(proposed.size()),
                                cap-int(ids.size())-int(proposed.size())});
                if (k<=0) return false;
                proposed.insert(proposed.end(),signature_ids.begin()+1,signature_ids.begin()+1+k);
                copied+=k;
                return true;
            };
            if constexpr (!std::is_same_v<Draft,Micro>) {
                if (guesses) draft.propose(vocab,proposed,guesses);
            } else if (guesses && !extend()) {
                int first=stats.passes ? draft.predict(Input(history).subspan(draft.length)) : draft.token;
                proposed.push_back(first);
                while (!extend() && int(proposed.size())<=guesses && draft.margin>=wide.threshold &&
                       !llama_vocab_is_eog(vocab,proposed.back()))
                    proposed.push_back(draft.advance(proposed.back()));
            }
            draft_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-before).count();
            auto predictions=verify_span(target,proposed,proposed.size());
            ++stats.passes;
            proposals+=proposed.size()-1;
            if (wide.primary) {
                int m=wide.primary,n=proposed.size();
                ++forks;
                branches+=1+bool(wide.start(1))+bool(wide.start(2));
                for (int i=0;i<3 && wide.start(i);i++) {
                    int src=wide.start(i),s=wide.split(i),extra=wide.end(i,n)-src;
                    if (predictions[s-1]!=proposed[src] ||
                        !std::equal(proposed.begin()+1,proposed.begin()+s,predictions.begin())) continue;
                    int base=target.length-n;
                    compact_path(target,base+src,base+s,extra);
                    std::copy_n(proposed.begin()+src,extra,proposed.begin()+s);
                    std::copy_n(predictions.begin()+src,extra,predictions.begin()+s);
                    m=s+extra;
                    ++alternate;
                    secondary+=i>0;
                    break;
                }
                stats.rejected+=n-m;
                wide.primary=wide.siblings=0;
                predictions.resize(m);
                proposed.resize(m);
            }
            [[maybe_unused]] int accepted=stats.accepted;
            bool more=commit(predictions,Input(proposed).subspan(1));
            if constexpr (!std::is_same_v<Draft,Micro>) {
                if (draft.soft_fan) draft.history.observe(stats.accepted-accepted);
                if (draft.adaptive_verify && guesses) {
                    if (draft.budget.positions()==1) draft.budget.skipped();
                    else draft.budget.observe(stats.accepted-accepted);
                }
            }
            if (!more) break;
        } while (true);
    }
};

#ifndef MICRO_FLASH
using Experiment=Verified<Micro>;
#endif
