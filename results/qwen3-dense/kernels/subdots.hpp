// Compiled only in the standalone row audit.
struct BookStream {
    CUstream side;
    CUevent ready,done;
    BookStream() {
        cuda_check(cuStreamCreate(&side,CU_STREAM_NON_BLOCKING));
        cuda_check(cuEventCreate(&ready,CU_EVENT_DISABLE_TIMING));
        cuda_check(cuEventCreate(&done,CU_EVENT_DISABLE_TIMING));
    }
    ~BookStream() {
        cuEventDestroy(ready);
        cuEventDestroy(done);
        cuStreamDestroy(side);
    }
};

struct Book {
    std::shared_ptr<BookStream> parallel;
    bool shared;
    int layer,slot,width,n,entries,dense,bits;
    CUdeviceptr order,base,index,positions,data,table,scales,words,tmp;
    CUfunction fill,lookup;

    Book(Micro &g,CUmodule mod,const Json &plan,bool local,bool overlap,bool compact) : shared(local) {
        if (overlap && local) parallel = std::make_shared<BookStream>();
        layer = plan.at("layer");
        width = plan.at("width");
        n = plan.at("n");
        entries = plan.at("entries");
        if (layer<1 || layer>36 || (width!=4 && width!=8 && width!=16 && width!=32)
                || n<1024 || n>8192 || n%8 || entries<=0 || entries%32 || entries>n*4096/width)
            throw std::runtime_error("Invalid subdot dimensions");
        slot = (layer-1)*4+2;
        auto &m = g.weights[slot];
        bits = m.bits;
        std::string layout = plan.value("layout","");
        bool reorder = layout=="learned" || layout=="random";
        if (reorder && (!compact || (n!=2048 && n!=4096)))
            throw std::runtime_error("Unsupported coordinate layout");
        if ((bits!=4 && bits!=5) || (compact && (!shared || width!=8)))
            throw std::runtime_error("Unsupported subdot format");
        dense = 2*ff-n;
        std::ifstream file(plan.at("file").get<std::string>(),std::ios::binary);
        auto read = [&]<class T>(std::vector<T> &v) {
            if (!file.read(reinterpret_cast<char *>(v.data()),v.size()*sizeof(T)))
                throw std::runtime_error("Truncated subdot plan");
        };
        std::vector<int> perm(2*ff),starts(128),pos(entries/32);
        std::vector<unsigned short> ids(n*4096/width);
        std::vector<int8_t> codes(entries*width);
        read(perm);
        read(starts);
        read(ids);
        read(pos);
        read(codes);
        order = g.alloc(perm.size()*4,perm.data());
        std::sort(perm.begin(),perm.end());
        for (int i=0; i<2*ff; ++i)
            if (perm[i]!=i) throw std::runtime_error("Invalid output permutation");
        for (int p : pos)
            if (p<0 || p>=4096/width) throw std::runtime_error("Invalid input position");
        for (int j=0; j<int(ids.size()); ++j) {
            int first = starts[j/(32/width)%128];
            if (first<0 || first>=entries-ids[j] || pos[(first+ids[j])/32]!=j%(4096/width))
                throw std::runtime_error("Mismatched lookup position");
        }
        auto kernel = [&](std::string name) {
            CUfunction fn;
            cuda_check(cuModuleGetFunction(&fn,mod,name.c_str()));
            return fn;
        };
        starts.push_back(entries);
        if (shared) {
            if ((n!=2048 && n!=4096 && !(compact && n==2560)) || starts.front()!=0)
                throw std::runtime_error("Unexpected shared table size");
            std::vector<unsigned short> transposed(ids.size());
            int k = 32/width;
            for (int b=0; b<128; ++b) {
                int size = starts[b+1]-starts[b];
                if (size<=0 || size>2*n) throw std::runtime_error("Shared table overflow");
                for (int r=0; r<n; ++r) {
                    for (int j=0; j<k; ++j) {
                        auto id = ids[(r*128+b)*k+j];
                        if (id>=size) throw std::runtime_error("Bad local index");
                        transposed[(b*n+r)*k+j] = id;
                    }
                }
            }
            ids.swap(transposed);
        }
        if (compact) {
            if (reorder) {
                std::vector<uint8_t> coords(4096);
                read(coords);
                for (int b=0; b<128; ++b) {
                    unsigned seen = 0;
                    for (int j=0; j<32; ++j) {
                        auto i = coords[b*32+j];
                        if (i>=32 || (seen&(1u<<i))) throw std::runtime_error("Invalid coordinate permutation");
                        seen |= 1u<<i;
                    }
                    if (starts[b+1]-starts[b]>2*n-32) throw std::runtime_error("No room for permuted input");
                }
                pos.resize(entries/32+coords.size()/4);
                std::memcpy(pos.data()+entries/32,coords.data(),coords.size());
            }
            // Launch the most expensive lanes first, preserving the original
            // order inside every lane and writing to its original location.
            auto cost = [&](int lane) {
                int count = 0;
                for (int b=lane; b<128; b+=32) count += starts[b+1]-starts[b];
                return count;
            };
            for (int i=0; i<32; ++i) starts.push_back(i);
            std::stable_sort(starts.begin()+129,starts.end(),[&](int a,int b) { return cost(a)>cost(b); });
            for (int b=0; b<128; ++b) {
                if (n<=2560 && starts[b+1]-starts[b]>4096) throw std::runtime_error("Table exceeds 12 bits");
                int offset[4]{};
                if (n>2560) {
                    for (int j=0; j<4; ++j) {
                        offset[j] = ids[(b*n)*4+j];
                        for (int r=1; r<n; ++r)
                            offset[j] = std::min(offset[j],int(ids[(b*n+r)*4+j]));
                        starts.push_back(offset[j]);
                    }
                }
                for (int r=0; r<n; ++r) {
                    auto ref = ids.data()+(b*n+r)*4;
                    uint64_t packed = 0;
                    for (int j=0; j<4; ++j) {
                        int id = ref[j]-offset[j];
                        if (id<0 || id>4095) throw std::runtime_error("Index exceeds 12 bits");
                        packed |= uint64_t(id)<<(12*j);
                    }
                    std::memcpy(ref,&packed,sizeof(packed));
                }
            }
            std::vector<int8_t> packed(entries*bits);
            for (int i=0; i<entries; ++i) {
                unsigned signs = 0;
                for (int j=0; j<4; ++j) {
                    int a = codes[8*i+j],b = codes[8*i+j+4];
                    packed[4*i+j] = (a&15)|((b&15)<<4);
                    signs |= ((a<0)|((b<0)<<4))<<j;
                }
                if (bits==5) packed[4*entries+i] = signs;
            }
            codes.swap(packed);
        }
        base = g.alloc(starts.size()*4,starts.data());
        index = g.alloc(ids.size()*2,ids.data());
        positions = g.alloc(pos.size()*4,pos.data());
        data = g.alloc(codes.size(),codes.data());
        table = g.alloc(shared ? 32*n*4 : entries*(width==32 ? 4 : 2));
        constexpr int plane = 2*ff*128;
        scales = g.alloc(plane*2);
        words = g.alloc(plane*4*bits+(bits==4 ? plane/2 : 0));
        tmp = g.alloc(dense*4);
        std::string prefix = reorder ? "ordered" : compact ? "compact" : "shared";
        fill = kernel(shared ? prefix+std::to_string(width)+"_"+std::to_string(n/512)
                             : "fill"+std::to_string(width));
        lookup = kernel(shared ? "finish_book" : "lookup"+std::to_string(width));
        g.launch(kernel("book_layout"),2*ff,1,128,m.scales,m.words,scales,words,order,bits,dense);
        if (shared) g.launch(kernel("transpose_layout"),n,1,128,m.scales,m.words,scales,words,order,bits,dense,
                             compact ? index : CUdeviceptr(0));
        cuda_check(g.status);
    }
    void run(Micro &g,CUdeviceptr x,CUdeviceptr y) const {
        if (parallel) {
            // Both paths consume the same x. Queue the small, uneven table
            // workload first and let dense CTAs occupy the remaining SMs.
            cuda_check(cuEventRecord(parallel->ready,g.stream));
            cuda_check(cuStreamWaitEvent(parallel->side,parallel->ready,0));
            std::swap(g.stream,parallel->side);
            g.launch(fill,32,1,512,scales,words,x,index,base,data,positions,table,dense,bits);
            std::swap(g.stream,parallel->side);
            cuda_check(cuEventRecord(parallel->done,parallel->side));
        }
        g.launch(g.projections[bits-4][1],dense/8,1,128,scales,words,x,tmp,128,2*ff,dense,1);
        if (shared) {
            if (parallel) cuda_check(cuStreamWaitEvent(g.stream,parallel->done,0));
            else g.launch(fill,32,1,512,scales,words,x,index,base,data,positions,table,dense,bits);
            g.launch(lookup,n/32,1,256,table,order,tmp,y,dense);
            return;
        }
        g.launch(fill,(entries+127)/128,1,128,data,positions,x,table,entries);
        g.launch(lookup,n/4,1,128,scales,words,x,index,base,table,order,tmp,y,dense,bits);
    }
};

static std::vector<Book> active_books;

static Json check_books(Micro &g,CUmodule mod,const Json &request,const llama_vocab *vocab) {
    const auto &plans = request.at("books");
    bool shared = request.value("shared",false);
    bool overlap = request.value("overlap",false);
    bool compact = request.value("compact",false);
    if (request.at("graph").get<bool>()) {
        Json layers = Json::array();
        for (const auto &p : plans) {
            active_books.emplace_back(g,mod,p,shared,overlap,compact);
            layers.push_back({{"layer",p.at("layer")},{"width",p.at("width")},{"n",p.at("n")}});
            if (p.contains("layout")) layers.back()["layout"] = p.at("layout");
        }
        auto result = decode(g,vocab,request.at("cases"));
        result["layers"] = layers;
        result["overlap"] = overlap;
        result["compact"] = compact;
        active_books.clear();
        return {{"graph",result}};
    }
    Json results = Json::array();
    int count = request.at("count");
    if (count<3000) throw std::runtime_error("Missing challenge inputs");
    std::vector<unsigned> ref(2*ff),actual(2*ff);
    int last = -1;
    CUdeviceptr inputs = 0;
    for (const auto &p : plans) {
        int layer = p.at("layer");
        if (last!=layer) {
            inputs = load_inputs(g,request,4*(layer-1)+2);
            last = layer;
        }
        size_t keep = g.allocations.size(),bytes = g.bytes;
        Book book(g,mod,p,shared,overlap,compact);
        auto &m = g.weights[book.slot];
        auto run = [&](bool reuse,int t) {
            auto x = inputs+t*qsize;
            if (reuse) book.run(g,x,g.scratch);
            else g.launch(g.projections[m.bits-4][1],m.rows/8,1,128,m.scales,m.words,x,g.scratch,
                          m.blocks,m.rows,m.rows,1);
        };
        for (int t=0; t<count; ++t) {
            run(false,t);
            cuda_check(g.status);
            cuda_check(cuMemcpyDtoH(ref.data(),g.scratch,ref.size()*4));
            run(true,t);
            cuda_check(g.status);
            cuda_check(cuMemcpyDtoH(actual.data(),g.scratch,actual.size()*4));
            if (ref!=actual) throw std::runtime_error("Subdot result changed at token "+std::to_string(t));
        }
        Json report = time_rows(g,run);
        report["shared"] = shared;
        report["overlap"] = overlap;
        report["compact"] = compact;
        report["layout"] = p.value("layout","");
        for (auto k : {"layer","width","n","entries","unique"}) report[k] = p.at(k);
        report["saved_words"] = (book.n*4096-book.entries*book.width)/4;
        report["checked"] = size_t(count)*2*ff;
        results.push_back(report);
        // Recycle per-plan scratch before allocating the next variant.
        while (g.allocations.size()>keep) {
            cuda_check(cuMemFree(g.allocations.back()));
            g.allocations.pop_back();
        }
        g.bytes = bytes;
    }
    return {{"subdots",results}};
}

struct DownTrial {
    int slot,tiles,threads;
    CUfunction compute,finish;
    CUdeviceptr perm,base,index,weights,meta,table,partial;
    void run(Micro &g,CUdeviceptr x,CUdeviceptr y) const {
        g.launch(compute,32*tiles,1,threads,x,perm,base,index,weights,meta,table,partial);
        g.launch(finish,4096/32,1,256,partial,CUdeviceptr(0),CUdeviceptr(0),y,0);
    }
};
static std::vector<DownTrial> active_down;

static Json check_down_books(Micro &g,CUmodule mod,const Json &request,const llama_vocab *vocab) {
    constexpr int rows = 4096, groups = 384, plane = rows*groups;
    bool packed = request.value("packed",false);
    bool graph = request.value("graph",false);
    int count = request.at("count");
    if (count<3000) throw std::runtime_error("Missing down inputs");
    CUfunction finish;
    cuda_check(cuModuleGetFunction(&finish,mod,"finish_book"));
    auto partial = g.alloc(32*rows*4);
    Json results = Json::array();
    int last = -1;
    CUdeviceptr inputs = 0;
    for (const auto &plan : request.at("down_books")) {
        std::string mode = plan.value("mode","");
        bool split = !mode.empty();
        bool skip_only = mode=="skip" || mode=="skip4" || mode=="skip2";
        if (split && (!packed || (mode!="joint" && !skip_only && mode!="share")))
            throw std::runtime_error("Unknown joint mode");
        CUfunction init,compute;
        std::string kernel = split ? (mode=="joint" ? "joint_both" : "joint_"+mode)
                                   : (packed ? "down_packed" : "down_book");
        cuda_check(cuModuleGetFunction(&init,mod,split ? "joint_scales" : "down_scales"));
        cuda_check(cuModuleGetFunction(&compute,mod,kernel.c_str()));
        int slot = plan.at("slot"),entries = plan.at("entries");
        if ((slot!=7 && slot!=11 && slot!=15) || entries<4*groups || entries>4*plane)
            throw std::runtime_error("Bad down plan");
        auto &m = g.weights[slot];
        if (m.bits!=5 || m.blocks!=groups || m.rows!=rows) throw std::runtime_error("Expected Q5 down");
        if (!graph && last!=slot) {
            inputs = load_inputs(g,request,slot);
            last = slot;
        }
        size_t keep = g.allocations.size(),bytes_before = g.bytes;
        std::ifstream file(plan.at("file").get<std::string>(),std::ios::binary);
        auto upload = [&]<class T>(std::vector<T> &v) {
            size_t bytes = v.size()*sizeof(T);
            if (!file.read(reinterpret_cast<char *>(v.data()),bytes)) throw std::runtime_error("Short down plan");
            return g.alloc(bytes,v.data());
        };
        std::vector<uint8_t> coords(groups*32);
        std::vector<int> starts(groups*5),codes(entries);
        std::vector<uint64_t> refs(plane),low(plane);
        std::vector<uint16_t> signs(plane);
        auto perm = upload(coords),base = upload(starts),index = upload(refs);
        auto weights = upload(low),negative = upload(signs);
        if (!file.read(reinterpret_cast<char *>(codes.data()),entries*4)) throw std::runtime_error("Short down codes");
        CUdeviceptr table;
        int table_bytes = 4*entries;
        if (packed) {
            table_bytes = 2*entries+(entries+1)/2;
            std::vector<uint8_t> bytes(table_bytes);
            auto src = reinterpret_cast<const int8_t *>(codes.data());
            for (int i=0; i<4*entries; ++i) {
                if (src[i]<-16 || src[i]>15) throw std::runtime_error("Not a Q5 code");
                bytes[i/2] |= (src[i]&15)<<(4*(i%2));
                bytes[2*entries+i/8] |= (src[i]<0)<<(i%8);
            }
            table = g.alloc(table_bytes,bytes.data());
        } else table = g.alloc(table_bytes,codes.data());
        for (int b=0; b<groups; ++b) {
            auto p = starts.data()+5*b;
            unsigned seen = 0;
            for (int j=0; j<32; ++j) {
                int c = coords[b*32+j];
                if (c>=32 || (seen&(1u<<c))) throw std::runtime_error("Bad down permutation");
                seen |= 1u<<c;
            }
            if (p[0]!=(b ? p[-1] : 0) || p[4]>entries || !std::is_sorted(p,p+5) || (!skip_only && p[4]-p[0]>8096))
                throw std::runtime_error("Bad down table range");
            for (int r=0; r<rows; ++r) {
                uint64_t v = refs[b*rows+r];
                for (int j=0; j<4; ++j)
                    if (int((v>>(12*j))&4095)>=p[j+1]-p[j]) throw std::runtime_error("Bad down index");
            }
        }
        if (starts.back()!=entries) throw std::runtime_error("Wrong down entry count");
        int net_bytes = plane*22-int(file.tellg())+4*entries-table_bytes;
        if (split) {
            // Each octet has its own coalesced low and high planes. In the
            // skip-only control, reconstruct the unshared 5-bit codes here.
            bool share = !skip_only;
            std::vector<uint8_t> pairs(plane*(share ? 6 : 10));
            auto src = reinterpret_cast<const int8_t *>(codes.data());
            for (int i=0;i<plane;++i) {
                for (int j=0;j<2;++j) {
                    unsigned id = (refs[i]>>(24*j))&0xffffffu;
                    int k = i+plane*j;
                    if (share) {
                        pairs[2*k] = id;
                        pairs[2*k+1] = id>>8;
                        pairs[4*plane+k] = id>>16;
                    } else {
                        for (int h=0;h<8;++h) {
                            int pos = starts[i/rows*5+2*j+h/4]+int((id>>(12*(h/4)))&4095);
                            int v = src[4*pos+h%4];
                            pairs[k*4+h%4] |= (v&15)<<(4*(h/4));
                            pairs[8*plane+k] |= (v<0)<<h;
                        }
                    }
                }
            }
            index = g.alloc(pairs.size(),pairs.data());
            auto meta = g.alloc(plane*4);
            g.launch(init,rows,1,groups,m.scales,negative,meta);
            negative = meta;
            if (!share) net_bytes = -int(coords.size());
        } else g.launch(init,rows,1,groups,m.scales,index);
        int tiles = mode=="skip4" ? 4 : mode=="skip2" ? 8 : 1;
        DownTrial trial{slot,tiles,tiles==1 ? 512 : 256,compute,finish,perm,base,index,weights,negative,table,partial};
        if (graph) {
            active_down.push_back(trial);
            continue;
        }
        auto run = [&](bool reuse,int t) {
            auto x = inputs+t*qsize;
            if (reuse) trial.run(g,x,g.scratch);
            else g.launch(g.projections[1][1],rows/8,1,128,m.scales,m.words,x,g.scratch,groups,rows,rows,1);
        };
        std::vector<unsigned> ref(rows),actual(rows);
        for (int t=0; t<count; ++t) {
            run(false,t);
            cuda_check(g.status);
            cuda_check(cuMemcpyDtoH(ref.data(),g.scratch,rows*4));
            run(true,t);
            cuda_check(g.status);
            cuda_check(cuMemcpyDtoH(actual.data(),g.scratch,rows*4));
            if (ref!=actual) throw std::runtime_error("Down result changed at input "+std::to_string(t));
        }
        Json report = time_rows(g,run);
        report["slot"] = slot;
        report["checked"] = count*rows;
        report["entries"] = entries;
        if (!split) report["saved_words"] = plane*4-entries;
        else {
            report["mode"] = mode;
            report["layout"] = plan.at("layout");
        }
        report["packed"] = packed;
        report["net_bytes"] = net_bytes;
        results.push_back(report);
        while (g.allocations.size()>keep) {
            cuda_check(cuMemFree(g.allocations.back()));
            g.allocations.pop_back();
        }
        g.bytes = bytes_before;
    }
    if (graph) {
        cuda_check(cuStreamSynchronize(g.stream));
        auto result = decode(g,vocab,request.at("cases"));
        for (const auto &trial : active_down) result["layers"].push_back(trial.slot/4+1);
        active_down.clear();
        return {{"graph",result}};
    }
    return {{"down_books",results}};
}
