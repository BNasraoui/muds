#define main micro_cli_main
#include "main.cpp"
#undef main
int main() {
    Micro draft("out/Qwen3-0.6B-Q8_0.gguf", true);
    int same = 0, other = 0;
    for (int i = 0; i < 128; ++i) {
        const Tokens pair = {42+i*17, 17+i*113};
        draft.run(pair);
        auto values = draft.logits;
        int first = argmax(values.data());
        values[first] = -INFINITY;
        int second = argmax(values.data());
        if (first / 256 == second / 256) ++same; else ++other;
        if (first != draft.token || draft.margin != draft.logits[first]-draft.logits[second])
            return 1;
        auto reference = draft.logits;
        draft.rewind(2*i);
        draft.predict({pair.data(),1});
        if (error(reference, draft.run({pair.data()+1,1})) != 0) return 2;
    }
    std::cout << "Exact two-token logits and runner-up margins: " << same
              << " same block, " << other << " distinct blocks\n";
}
