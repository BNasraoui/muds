#pragma once

constexpr int adaptive_width = -1, hybrid_width = -2;

// Prefer the longest recent match. Only propose tokens already present in
// this request's confirmed history. The target still validates every ID.
static Input lookup_suffix(Input history, int limit) {
    const int end = int(history.size());
    int best = 3, source = -1;
    for (int i = end-3; i > best; --i) {
        int length = 0;
        while (length < i && history[i-1-length] == history[end-1-length]) ++length;
        if (length > best) {
            best = length;
            source = i;
        }
    }
    if (source < 0) return {};
    return history.subspan(source, std::min(limit, end-source));
}

// Input to a verifier pass: the confirmed token plus up to seven guesses.
// Each row predicts the following token. Only a contiguous run of correct
// guesses may be committed; the first disagreeing prediction is the bonus.
struct DecodeStats {
    int passes = 0, accepted = 0, rejected = 0;
    int lookups = 0, lookup_accepted = 0;
};

template<class Emit>
DecodeStats decode_greedy(Micro &target, Micro *draft, int width, const llama_vocab *vocab,
                          Tokens &history, int next, int limit, Emit emit) {
    DecodeStats stats;
    const bool adaptive = width < 0;
    const float threshold = 1.5f;
    int left = limit;
    while (left > 0) {
        emit(next);
        if (llama_vocab_is_eog(vocab, next) || --left == 0) break;
        history.push_back(next);
        ++stats.passes;
        if (!width || left == 1) {
            next = target.feedback ? target.advance(next) : target.predict({&next, 1});
            continue;
        }

        int guesses = std::min(adaptive ? Micro::max_verify-1 : width, left-1);
        Tokens proposed{next};
        Input found = width == hybrid_width ? lookup_suffix(history, guesses) : Input{};
        const bool lookup = !found.empty();
        if (lookup) {
            ++stats.lookups;
            proposed.insert(proposed.end(), found.begin(), found.end());
        } else {
            // After a lookup, catch the draft up only when it is needed.
            proposed.push_back(draft->predict(Input(history).subspan(draft->length)));
            while (int(proposed.size()) <= guesses && !llama_vocab_is_eog(vocab, proposed.back()) &&
                   (!adaptive || draft->margin >= threshold))
                proposed.push_back(draft->advance(proposed.back()));
        }
        auto predictions = target.verify(proposed);
        size_t match = 0;
        while (match+1 < proposed.size() && predictions[match] == proposed[match+1] &&
               !llama_vocab_is_eog(vocab, predictions[match])) {
            emit(predictions[match]);
            history.push_back(predictions[match]);
            --left;
            ++match;
        }
        stats.accepted += match;
        if (lookup) stats.lookup_accepted += match;
        stats.rejected += proposed.size()-1-match;
        next = predictions[match];
        target.rewind(history.size());
        draft->rewind(std::min(draft->length, target.length));
    }
    return stats;
}

// Measure actual autoregressive answers. Reset both histories between trials
// and include draft prefill in the first-token cost. No response cache.
void speed(Micro &target, Micro &draft, const llama_vocab *vocab, const std::string &prompt,
           const Tokens &input, int count, int mode) {
    using Json = nlohmann::json;
    Json runs = Json::array();
    Tokens baseline;
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
    const char *reps = std::getenv("MICRO_REPS");
    int trials = reps ? std::clamp(std::stoi(reps), 1, 10) : 1;
    std::vector<int> widths{0,1,2,3,4,5,6,7};
    if (mode == adaptive_width) widths = {0,3,adaptive_width};
    if (mode == hybrid_width) widths = {0,adaptive_width,hybrid_width};
    for (int width : widths) {
        Json prefill = Json::array(), decode = Json::array();
        DecodeStats stats;
        for (int trial = 0; trial < trials; ++trial) {
            Tokens history = input, answer;
            target.rewind(0);
            draft.rewind(0);
            auto start = Clock::now();
            int first = target.predict(input);
            if (width) draft.predict(input);
            auto ready = Clock::now();
            stats = decode_greedy(target, &draft, width, vocab, history, first, count,
                                  [&](int id) { answer.push_back(id); });
            auto end = Clock::now();
            if (baseline.empty()) baseline = answer;
            if (answer != baseline) throw std::runtime_error("Verifier diverged from greedy decoding");
            prefill.push_back(ms(start, ready));
            decode.push_back(ms(ready, end));
        }
        Json label = width;
        if (width == adaptive_width) label = "auto";
        if (width == hybrid_width) label = "hybrid";
        runs.push_back({{"draft", label}, {"lookups", stats.lookups},
                        {"lookup_accepted", stats.lookup_accepted},
                        {"ids", baseline}, {"passes", stats.passes},
                        {"accepted", stats.accepted}, {"rejected", stats.rejected},
                        {"prefill_ms", prefill}, {"decode_ms", decode}});
    }
    std::cout << Json{{"prompt", prompt}, {"tokens", input.size()}, {"runs", runs}} << std::endl;
}
