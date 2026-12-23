// External Micro benchmark client of the stock libllama API.
#include <llama.h>
#include <nlohmann/json.hpp>
#include <iostream>
#include <string>
#include <chrono>
#include <vector>
#include <algorithm>
using Json=nlohmann::json;
using Clock=std::chrono::steady_clock;
using Tokens=std::vector<llama_token>;
int main(int argc,char **argv) try {
    if (argc!=4 || std::string(argv[3])!="fresh") return 2;
    llama_backend_init();
    if (!llama_supports_gpu_offload()) return 3;
    auto cfg=llama_model_default_params();
    cfg.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],cfg);
    if (!model) return 4;
    auto *vocab=llama_model_get_vocab(model);
    auto p=llama_context_default_params();
    p.n_ctx=2048;
    p.n_batch=1024;
    p.n_ubatch=512;
    p.n_threads=p.n_threads_batch=4;
    p.type_k=p.type_v=GGML_TYPE_F16;
    p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx=llama_init_from_model(model,p);
    if (!ctx) return 5;
    auto *sampler=llama_sampler_init_greedy();
    std::cout<<Json{{"mode","fresh"},{"target",argv[1]},{"engine","CUDA llama.cpp b8057"},
                    {"context_limit",p.n_ctx},{"kv","f16"},{"flash_attn",true},{"threads",4}}<<std::endl;
    auto ns=[](auto t){return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count();};
    auto predict=[&](llama_token *tokens,int count) {
        if (llama_decode(ctx,llama_batch_get_one(tokens,count))!=0) throw std::runtime_error("decode");
        return llama_sampler_sample(sampler,ctx,-1);
    };
    std::string line;
    while (std::getline(std::cin,line)) {
        auto start=Clock::now();
        auto request=Json::parse(line);
        auto prompt="<|im_start|>user\n"+request.at("prompt").get<std::string>()+
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        int cap=request.at("cap");
        Tokens input(p.n_ctx);
        int n=llama_tokenize(vocab,prompt.data(),prompt.size(),input.data(),input.size(),true,true);
        if (n<=0 || cap<1 || n+cap>int(p.n_ctx)) throw std::runtime_error("context");
        llama_memory_clear(llama_get_memory(ctx),false);
        llama_sampler_reset(sampler);
        auto prefill=Clock::now();
        Tokens ids{predict(input.data(),n)};
        auto ready=Clock::now();
        while (int(ids.size())<cap && !llama_vocab_is_eog(vocab,ids.back()))
            ids.push_back(predict(&ids.back(),1));
        auto render=Clock::now();
        std::string text;
        for (int id:ids) if (!llama_vocab_is_eog(vocab,id)) {
            char buf[2048];
            int len=llama_token_to_piece(vocab,id,buf,sizeof(buf),0,true);
            if (len<0) throw std::runtime_error("piece");
            text.append(buf,len);
        }
        auto end=Clock::now();
        Json row={{"task",request.at("task")},{"input",n},{"ids",ids},{"text",text},
                  {"eog",llama_vocab_is_eog(vocab,ids.back())},{"reused",0},{"draft_reused",0},
                  {"tokenize_ns",ns(prefill-start)},{"prefill_ns",ns(ready-prefill)},
                  {"decode_ns",ns(render-ready)},{"render_ns",ns(end-render)}};
        std::cout<<row.dump(-1,' ',false,Json::error_handler_t::replace)<<std::endl;
    }
    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
} catch (const std::exception &e) {std::cerr<<e.what()<<"\n";return 1;}
