// Offline token frequencies only: no sequences, request data or predictions.
#include <llama.h>
#include <fstream>
#include <iostream>
#include <memory>
#include "lexicon.hpp"

int main(int argc,char **argv) {
    if (argc<3) return 2;
    llama_log_set([](ggml_log_level,const char *,void *){},nullptr);
    llama_backend_init();
    auto cfg=llama_model_default_params();
    cfg.vocab_only=true;
    cfg.n_gpu_layers=0;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],cfg),llama_model_free);
    if (!model) return 2;
    auto vocab=llama_model_get_vocab(model.get());
    std::vector<int> counts(llama_vocab_n_tokens(vocab));
    for (int i=2;i<argc;i++) {
        std::ifstream file(argv[i]);
        if (!file) return 2;
        std::string text((std::istreambuf_iterator<char>(file)),{});
        if (text.empty()) continue;
        std::vector<llama_token> tokens(text.size());
        int n=llama_tokenize(vocab,text.data(),text.size(),tokens.data(),tokens.size(),false,false);
        if (n<0) return 2;
        for (int j=0;j<n;j++) ++counts.at(tokens[j]);
    }
    auto ids=ranked_ids(counts);
    std::cout.write(reinterpret_cast<const char *>(ids.data()),ids.size()*sizeof(int));
    return std::cout.good()?0:1;
}
