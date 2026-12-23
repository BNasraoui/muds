#ifdef MICRO_GPU
#include "micro.h"
#include "gpu/shapes.hpp"
#include <fcntl.h>
#include <future>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef MICRO_LONG
constexpr int context_len = 2048;
#else
constexpr int context_len = 1024;
#endif
constexpr int batch = 64, width = 1024, vocab_size = 151936;
constexpr int long_context = 2048;
#else
#include "qwen.h"
#include "projection.hpp"
#include <omp.h>
#endif
#include <llama.h>
#include <gguf.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include "gpu/repeat.hpp"

using Tokens = std::vector<llama_token>;
using Input = std::span<const llama_token>;
using Vector = std::vector<float>;
using Clock = std::chrono::steady_clock;

#ifndef MICRO_GPU
// One OpenMP team per layer, using the same workers as the projections.
// Each call receives a disjoint pair of output heads and only its causal prefix.
extern "C" uint32_t qwen_attention(uint64_t start, const float *q, size_t nq, const float *keys,
                                   size_t nk, const float *values, size_t nv, float *y, size_t ny) {
    const size_t n = nq / (2 * width);
    assert(nq == ny && nq == n * 2 * width && nk == nv && nk == context_len * width);
    assert(start + n <= context_len);
    uint32_t ok = 1;
#pragma omp parallel for schedule(static) reduction(&:ok)
    for (int h = 0; h < 8; ++h) {
        const size_t base = h * context_len * 128;
        for (size_t t = 0; t < n; ++t) {
            const size_t offset = t * 2 * width + h * 256;
            const size_t span = (start + t + 1) * 128;
            ok &= qwen_pair(start + t + 1, q + offset, 256, keys + base, span,
                            values + base, span, y + offset, 256);
        }
    }
    return ok;
}

#endif

#ifdef MICRO_GPU
// Map the original GGUF while packing device planes. A 4B model would
// otherwise need another full 4 GB heap copy before the first GPU upload.
struct MappedFile {
    void *data = MAP_FAILED;
    size_t size = 0;
    void open(const char *path) {
        int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd == -1) throw std::runtime_error("Cannot open GGUF");
        struct stat st{};
        if (fstat(fd, &st) == 0 && st.st_size > 0) {
            size = st.st_size;
            data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
        if (data == MAP_FAILED) throw std::runtime_error("Cannot map GGUF");
    }
    ~MappedFile() {
        if (data != MAP_FAILED) munmap(data, size);
    }
};
#endif

struct Weights {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> storage{nullptr, ggml_free};
#ifdef MICRO_GPU
    MappedFile mapping;
    Shape shape{};
    const ggml_tensor *output = nullptr;
    std::vector<const ggml_tensor *> matrices;
#endif
    Vector norm, phase;

    explicit Weights(const char *path, int positions = context_len) : phase(positions * 128) {
        ggml_context *data = nullptr;
#ifdef MICRO_GPU
        constexpr bool metadata_only = true;
#else
        constexpr bool metadata_only = false;
#endif
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(path, {metadata_only, &data}), gguf_free);
        if (!file)
            throw std::runtime_error("GGUF load failed");
        storage.reset(data);
#ifdef MICRO_GPU
        auto dimension = [&](const char *key) -> int {
            auto id = gguf_find_key(file.get(), key);
            if (id < 0 || gguf_get_kv_type(file.get(), id) != GGUF_TYPE_UINT32)
                throw std::runtime_error(std::string("Expected Qwen3 metadata: ") + key);
            return gguf_get_val_u32(file.get(), id);
        };
        int hidden = dimension("qwen3.embedding_length");
        for (auto s : models)
            if (s.hidden == hidden) shape = s;
        if (!shape.hidden || shape.layers != dimension("qwen3.block_count") ||
            shape.ff != dimension("qwen3.feed_forward_length") ||
            shape.heads != dimension("qwen3.attention.head_count") ||
            dimension("qwen3.attention.head_count_kv") != 8 ||
            dimension("qwen3.attention.key_length") != 128 ||
            dimension("qwen3.attention.value_length") != 128 ||
            (gguf_find_tensor(file.get(), "output.weight") >= 0) != shape.untied)
            throw std::runtime_error("Expected Qwen3 0.6B/1.7B/4B Q8_0 or 8B Q5_0/Q4_K_M");
        auto *emb = ggml_get_tensor(data, "token_embd.weight");
        const bool mixed = shape.untied && emb && emb->type == GGML_TYPE_Q4_K;
        const auto projection_type = mixed ? GGML_TYPE_Q4_K :
                                     shape.untied ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0;
        int layers = shape.layers, ff = shape.ff, query = shape.heads * 128;
        matrices.resize(7 * layers + 1);
        mapping.open(path);
        auto base = gguf_get_data_offset(file.get());
        for (auto *t = ggml_get_first_tensor(data); t; t = ggml_get_next_tensor(data, t)) {
            auto id = gguf_find_tensor(file.get(), t->name);
            if (id < 0) throw std::runtime_error("Missing tensor");
            auto offset = gguf_get_tensor_offset(file.get(), id);
            if (base > mapping.size || offset > mapping.size - base ||
                ggml_nbytes(t) > mapping.size - base - offset)
                throw std::runtime_error("Truncated GGUF");
            t->data = static_cast<char *>(mapping.data) + base + offset;
        }
#else
        constexpr int hidden = width, layers = 28, ff = 3072, query = 2048;
        constexpr auto projection_type = GGML_TYPE_Q8_0;
#endif
        auto tensor = [&](const std::string &name, int cols, int rows = 1) {
            auto *t = ggml_get_tensor(data, (name + ".weight").c_str());
            auto type = rows == 1 ? GGML_TYPE_F32 : name == "output" ? GGML_TYPE_Q6_K : projection_type;
#ifdef MICRO_GPU
            if (mixed && t && t->type == GGML_TYPE_Q6_K &&
                (name.ends_with(".attn_v") || name.ends_with(".ffn_down")))
                type = GGML_TYPE_Q6_K;
#endif
            if (!t || t->ne[0] != cols || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1 ||
                !ggml_is_contiguous(t) || t->type != type)
                throw std::runtime_error("Unsupported Qwen3 tensor: " + name);
            if (rows == 1) {
                const float *w = static_cast<float *>(t->data);
                norm.insert(norm.end(), w, w + cols);
            }
            return t;
        };
        tensor("output_norm", hidden);
        matrices.back() = tensor("token_embd", hidden, vocab_size);
#ifdef MICRO_GPU
        if (shape.untied) output = tensor("output", hidden, vocab_size);
#endif
        for (int l = 0; l < layers; ++l) {
            const auto p = "blk." + std::to_string(l) + ".";
            tensor(p + "attn_norm", hidden);
            tensor(p + "attn_q_norm", 128);
            tensor(p + "attn_k_norm", 128);
            tensor(p + "ffn_norm", hidden);
            auto *m = matrices.data() + l * 7;
            m[0] = tensor(p + "attn_q", hidden, query);
            m[1] = tensor(p + "attn_k", hidden, 1024);
            m[2] = tensor(p + "attn_v", hidden, 1024);
            m[3] = tensor(p + "attn_output", query, hidden);
            m[4] = tensor(p + "ffn_gate", hidden, ff);
            m[5] = tensor(p + "ffn_up", hidden, ff);
            m[6] = tensor(p + "ffn_down", ff, hidden);
        }
        const float step = std::pow(1000000.f, -2.f / 128);
        for (int p = 0; p < positions; ++p) {
            float angle = p;
            for (int i = 0; i < 128; i += 2, angle *= step) {
                phase[p * 128 + i] = std::cos(angle);
                phase[p * 128 + i + 1] = std::sin(angle);
            }
        }
    }
};

#ifdef MICRO_GPU
#include "gpu/runtime.hpp"
using Blood = Micro;
#else
struct Blood : Weights {
    using Weights::Weights;
    Vector keys = Vector(28 * width * context_len), values = Vector(keys.size());
    Vector x = Vector(batch * width), tmp = Vector(x.size());
    Vector q = Vector(2 * x.size()), ctx = Vector(q.size());
    Vector gate = Vector(3 * x.size()), up = Vector(gate.size());
    Vector logits = Vector(vocab_size);
    int length = 0;
    void rewind(int n) {
        if (n < 0 || n > length)
            throw std::runtime_error("Invalid prefix");
        length = n;
    }
    const float *run(Input ids) {
        if (ids.empty() || ids.size() > size_t(context_len - length))
            throw std::runtime_error("Invalid input length");
        const auto decode = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;
        const auto *table = static_cast<const Block *>(matrices.back()->data);
        while (!ids.empty()) {
            const int n = std::min<int>(batch, ids.size());
            for (int i = 0; i < n; ++i) {
                if (ids[i] < 0 || ids[i] >= vocab_size)
                    throw std::runtime_error("Bad token");
                decode(table + ids[i] * (width / 32), x.data() + i * width, width);
            }
#define BUF(v) v.data(), v.size()
            if (!qwen_forward(length, n, BUF(norm), BUF(phase), BUF(keys), BUF(values), BUF(x), BUF(tmp),
                              BUF(q), BUF(ctx), BUF(gate), BUF(up), logits.data(),
                              ids.size() == size_t(n) ? logits.size() : 0))
                throw std::runtime_error("Blood forward failed: trap " +
                                         std::to_string(blood_last_trap_code()));
#undef BUF
            ids = ids.subspan(n);
            length += n;
        }
        return logits.data();
    }
};
#endif

#ifdef QWEN_BENCH
#include "bench-adapter.hpp"
#else
struct Reference {
    llama_context *ctx;
    Reference(llama_model *model, int threads) {
        auto p = llama_context_default_params();
        p.n_ctx = context_len;
        p.n_batch = context_len;
        p.n_ubatch = batch;
        p.n_threads = p.n_threads_batch = threads;
        p.type_k = p.type_v = GGML_TYPE_F32;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx = llama_init_from_model(model, p);
        if (!ctx)
            throw std::runtime_error("llama context failed");
    }
    ~Reference() { llama_free(ctx); }
    void rewind(int n) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, n, -1))
            throw std::runtime_error("llama rewind failed");
    }
    const float *run(Input ids) {
        auto b = llama_batch_get_one(const_cast<llama_token *>(ids.data()), ids.size());
        if (llama_decode(ctx, b))
            throw std::runtime_error("llama_decode failed");
        return llama_get_logits_ith(ctx, -1);
    }
};

int argmax(const float *v) { return std::max_element(v, v + vocab_size) - v; }

template<class Engine>
int predict(Engine &engine, Input ids) { return argmax(engine.run(ids)); }
#ifdef MICRO_GPU
int predict(Micro &engine, Input ids) { return engine.predict(ids); }
#endif

Tokens tokenize(const llama_vocab *vocab, const std::string &text, int count, int capacity = context_len) {
    Tokens ids(capacity);
    int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, true);
    if (n <= 0 || n + count > capacity)
        throw std::length_error("Prompt and output must fit in the " + std::to_string(capacity) + "-token context");
    ids.resize(n);
    return ids;
}

std::string piece(const llama_vocab *vocab, int token) {
    char buf[2048];
    int len = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);
    if (len < 0)
        throw std::runtime_error("Token too long");
    return std::string(buf, len);
}

#ifdef MICRO_GPU
#include "gpu/spec.hpp"
#endif

static volatile std::sig_atomic_t cancelled = 0;

// Install only while generating in an interactive terminal. Keep CUDA,
// cache cleanup and terminal I/O outside the signal handler.
struct InterruptAnswer {
    using Handler = void (*)(int);
    Handler previous = SIG_ERR;
    explicit InterruptAnswer(bool active) {
        cancelled = 0;
        if (active) previous = std::signal(SIGINT, [](int) { cancelled = 1; });
    }
    ~InterruptAnswer() {
        if (previous != SIG_ERR) std::signal(SIGINT, previous);
    }
};

enum class StopAnswer { interrupted, repetition };

// The queue lives for one fixed model and greedy decoding configuration.
// A reply hit never touches the active KV prefix (it may belong to another request).
struct Session {
    struct Reply {
        std::string prompt, answer;
        size_t tokens;
        bool truncated;
    };
    Tokens history;
    std::vector<Reply> replies;
#ifdef MICRO_GPU
    std::unique_ptr<Micro> draft;
    int guesses = 0;
#endif
};

void complete(Blood &b, const llama_vocab *vocab, Session &session, const std::string &text, int count,
              bool json, bool warm = false) {
#ifdef MICRO_GPU
    const int capacity = b.capacity;
#else
    const int capacity = context_len;
#endif
    auto emit = [&](const std::string &answer, size_t tokens, size_t skipped, bool cached, bool truncated) {
        if (json) {
            nlohmann::json row = {{"reused", skipped}, {"prompt", tokens},
                                  {"text", answer}, {"cached", cached}};
            std::cout << row.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
        } else if (cached) {
            std::cout << answer;
        }
        std::cout << std::endl;
        if (!json && truncated) {
            if (count >= capacity - int(tokens))
                std::cerr << "Micro: reached the " << capacity << "-token context. Shorten the prompt or request a shorter answer.\n";
            else
                std::cerr << "Micro: reached the output limit of " << count << " token"
                          << (count == 1 ? "" : "s") << ". Omit the token limit for a longer answer.\n";
        }
    };
    if (warm || json) {
        for (const auto &reply : session.replies) {
            if (reply.prompt == text) {
                emit(reply.answer, reply.tokens, reply.tokens, true, reply.truncated);
                return;
            }
        }
    }
    auto ids = tokenize(vocab, text, json ? count : 1, capacity);
    count = std::min(count, capacity - int(ids.size()));
    auto &history = session.history;
    // Only a contiguous token prefix can be reused. Re-run the last input
    // token even for an exact match, since the old logits were not saved.
    size_t p = 0;
    while (p < history.size() && p + 1 < ids.size() && history[p] == ids[p])
        ++p;
    b.rewind(p);
    history = ids;
    int token = predict(b, Input(ids).subspan(p));
    std::string answer;
    int written = 0;
    Tokens generated;
    const char *guard = std::getenv("MICRO_REPEAT_GUARD");
    const bool detect_loop = !json && (!guard || std::string(guard) != "0");
    auto write = [&](int id) {
        if (cancelled) throw StopAnswer::interrupted;
        if (llama_vocab_is_eog(vocab, id)) return;
        if (detect_loop) {
            generated.push_back(id);
            if (repeating_suffix(generated)) throw StopAnswer::repetition;
        }
        ++written;
        auto part = piece(vocab, id);
        if (json || warm)
            answer += part;
        if (!json)
            std::cout << part << std::flush;
    };
#ifdef MICRO_GPU
    if (session.draft)
        session.draft->rewind(std::min(int(p), session.draft->length));
    decode_greedy(b, session.draft.get(), session.guesses, vocab, history, token, count, write);
#else
    for (int i = 0; i < count; ++i) {
        if (llama_vocab_is_eog(vocab, token)) break;
        write(token);
        if (i + 1 < count) {
            history.push_back(token);
            token = predict(b, {&token, 1});
        }
    }
#endif
    emit(answer, ids.size(), p, false, written == count);
    if (warm || json) {
        if (session.replies.size() == 16) session.replies.erase(session.replies.begin());
        session.replies.push_back({text, std::move(answer), ids.size(), written == count});
    }
}

double error(const Vector &a, const float *b) {
    double worst = 0;
    for (int j = 0; j < vocab_size; ++j) {
        if (!std::isfinite(b[j]))
            throw std::runtime_error("Nonfinite logit");
        worst = std::max(worst, std::abs(double(a[j]) - b[j]));
    }
    return worst;
}

void compare(Blood &b, Reference &r, Input prompt, int count, const llama_vocab *vocab) {
    b.run(prompt);
    const auto full = b.logits;
#ifdef MICRO_GPU
    int selected = b.token;
    b.advance(selected);
    b.download();
    auto feedback = b.logits;
    b.rewind(prompt.size());
    double feedback_error = error(feedback, b.run({&selected, 1}));
    int gpu_agree = 0;
#endif
    const int mid = prompt.size() / 2;
    b.rewind(mid);
    // Replace the suffix twice: stale entries must never affect attention.
    b.run(Tokens{42, 7});
    b.rewind(mid);
    double replay = error(full, b.run(prompt.subspan(mid)));
    b.rewind(0);
    for (auto id : prompt)
        b.run({&id, 1});
    double split = error(full, b.logits.data());
    const float *ref = r.run(prompt);
    int agree = 0;
    double worst = 1, kl = 0;
    for (int i = 0; i <= count; ++i) {
        const float *test = b.logits.data();
        auto token = argmax(ref);
        int candidate = argmax(test);
#ifdef MICRO_GPU
        gpu_agree += candidate == b.token;
#endif
        agree += token == candidate;
        if (token != candidate)
            std::cerr << "Position " << i << ": llama.cpp " << std::quoted(piece(vocab, token))
                      << " vs Blood " << std::quoted(piece(vocab, candidate)) << "; logit margins "
                      << ref[token] - ref[candidate] << ", " << test[candidate] - test[token] << '\n';
        double dot = 0, aa = 0, bb = 0, a_sum = 0, b_sum = 0, divergence = 0;
        for (int j = 0; j < vocab_size; ++j) {
            const double a = ref[j], v = test[j];
            if (!std::isfinite(a + v))
                throw std::runtime_error("Nonfinite logits");
            dot += a * v;
            aa += a * a;
            bb += v * v;
            const double pa = a - ref[token], pb = v - test[candidate];
            a_sum += std::exp(pa);
            b_sum += std::exp(pb);
            divergence += std::exp(pa) * (pa - pb);
        }
        kl += divergence / a_sum + std::log(b_sum / a_sum);
        worst = std::min(worst, dot / std::sqrt(aa * bb));
        if (i < count) {
            ref = r.run({&token, 1});
            b.run({&token, 1});
        }
    }
    std::cout << std::setprecision(10) << "{\"positions\":" << count + 1 << ",\"top1_agree\":" << agree
              << ",\"min_cosine\":" << worst << ",\"mean_kl\":" << kl / (count + 1)
              << ",\"replay_max_error\":" << replay << ",\"split_max_error\":" << split
#ifdef MICRO_GPU
              << ",\"gpu_argmax_agree\":" << gpu_agree << ",\"feedback_max_error\":" << feedback_error
#endif
              << "}\n";
}

template <class Engine>
void measure(Engine &engine, Input prompt, Input forced, int prefix, int round, const char *name) {
    auto start = Clock::now();
    engine.rewind(0);
    auto next = predict(engine, prompt);
    auto prefilled = Clock::now();
    int checksum = next;
    for (auto id : forced)
        checksum += predict(engine, {&id, 1});
    auto decoded = Clock::now();
    engine.rewind(prefix);
    if (predict(engine, prompt.subspan(prefix)) != next)
        throw std::runtime_error("Prefix reuse changed the prediction");
    auto end = Clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (round >= 0)
        std::cout << name << ',' << round << ',' << prompt.size() << ',' << forced.size() << ','
                  << prefix << ',' << ms(start, prefilled) << ',' << ms(prefilled, decoded) << ','
                  << ms(decoded, end) << ',' << checksum << std::endl;
}

int main(int argc, char **argv) try {
    if (argc < 5 || argc > 6)
        throw std::runtime_error("qwen FILE generate|reuse|warm|check|bench PROMPT TOKENS [THREADS]");
    const std::string cmd = argv[2], text = argv[3];
    const bool interactive = cmd == "warm" || cmd == "generate";
#ifdef MICRO_GPU
    const int capacity = interactive ? long_context : context_len;
#else
    const int capacity = context_len;
#endif
    int count = interactive && std::string(argv[4]) == "auto" ? capacity : std::stoi(argv[4]);
    int threads = argc == 6 ? std::stoi(argv[5]) : 4;
    if (count < 1 || (!interactive && count >= capacity) || threads < 1 || threads > 64)
        throw std::runtime_error("Bad count");
#ifndef MICRO_GPU
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#endif
    llama_log_set(
        [](ggml_log_level level, const char *msg, void *) {
            if (level == GGML_LOG_LEVEL_ERROR)
                std::cerr << msg;
        },
        nullptr);
    llama_backend_init();
    auto config = llama_model_default_params();
    config.n_gpu_layers = 0;
    config.vocab_only = cmd == "generate" || cmd == "reuse" || cmd == "warm";
#ifdef MICRO_GPU
    config.vocab_only |= cmd == "speed";
    const bool gpu_ref = !config.vocab_only && std::getenv("MICRO_CUDA_REFERENCE");
    if (gpu_ref) {
        if (!llama_supports_gpu_offload()) throw std::runtime_error("Load CUDA llama.cpp libraries");
        config.n_gpu_layers = 99;
    }
#endif
    auto load = [&] {
        return std::unique_ptr<llama_model, decltype(&llama_model_free)>(
            llama_model_load_from_file(argv[1], config), llama_model_free);
    };
#ifdef MICRO_GPU
    // The vocabulary parser and CUDA upload only share the read-only GGUF.
    // Keep GPU reference initialization on the thread that owns the context.
    auto pending = std::async(config.vocab_only ? std::launch::async : std::launch::deferred, load);
    Blood b(argv[1], false, capacity);
    auto owner = pending.get();
#else
    auto owner = load();
    Blood b(argv[1]);
#endif
    auto *model = owner.get();
    if (!model)
        throw std::runtime_error("Cannot load GGUF");
    auto *vocab = llama_model_get_vocab(model);
#ifdef MICRO_GPU
    std::cerr << "Micro: " << b.bytes << " bytes on CUDA:0, sm_61\n";
#endif
    if (config.vocab_only) {
        Session session;
#ifdef MICRO_GPU
        if (const char *s = std::getenv("SPEC")) {
            if (std::string(s) == "auto") session.guesses = adaptive_width;
            else if (std::string(s) == "hybrid") session.guesses = hybrid_width;
            else if (s[0] >= '0' && s[0] <= '7' && !s[1]) session.guesses = s[0]-'0';
            else throw std::runtime_error("Expected SPEC=auto, hybrid or 0..7");
        }
        if (session.guesses || cmd == "speed") {
            if (!b.shape.untied)
                throw std::runtime_error("Speculation requires Qwen3-8B and SPEC=auto, hybrid or 1..7");
            const char *path = std::getenv("MICRO_DRAFT");
            session.draft = std::make_unique<Micro>(path ? path : "out/Qwen3-0.6B-Q8_0.gguf",
                                                    session.guesses < 0, capacity);
            if (session.draft->shape.hidden != 1024) throw std::runtime_error("Expected Qwen3-0.6B draft");
            std::cerr << "Draft: " << session.draft->bytes << " bytes\n";
        }
#endif
        auto respond = [&](const std::string &prompt, bool warm, bool terminal) {
            InterruptAnswer interrupt(terminal);
            if (terminal) std::cerr << "Micro> " << std::flush;
            try {
                complete(b, vocab, session, prompt, count, cmd == "reuse", warm);
            } catch (StopAnswer reason) {
                // A cancellation may land inside a partially accepted
                // verification block. Never reuse or cache its unfinished reply.
                session.history.clear();
                b.rewind(0);
#ifdef MICRO_GPU
                if (session.draft) session.draft->rewind(0);
#endif
                std::cout << std::endl;
                std::cerr << (reason == StopAnswer::interrupted
                              ? "Micro: Answer cancelled.\n"
                              : "Micro: stopped a repeating answer.\n");
            }
        };
        if (cmd == "generate")
            respond(text, false, false);
        else {
            std::string line;
            const bool warm = cmd == "warm";
            bool initial = warm && text != "-";
#ifdef MICRO_GPU
            const bool terminal = warm && isatty(STDIN_FILENO) && isatty(STDERR_FILENO);
#else
            const bool terminal = false;
#endif
            for (;;) {
                if (initial) {
                    line = text;
                    initial = false;
                } else {
                    if (terminal) std::cerr << "You> " << std::flush;
                    if (!std::getline(std::cin, line)) {
                        if (terminal) std::cerr << '\n';
                        break;
                    }
                }
                if (warm || cmd == "speed") {
                    if (line.empty()) continue;
                    auto formatted = "<|im_start|>user\n" + line +
                                     "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
#ifdef MICRO_GPU
                    if (cmd == "speed") {
                        speed(b, *session.draft, vocab, line, tokenize(vocab, formatted, count), count,
                              session.guesses);
                        continue;
                    }
#endif
                    line = std::move(formatted);
                }
                try {
                    respond(line, warm, terminal);
                } catch (const std::length_error &error) {
                    if (!warm) throw;
                    std::cerr << error.what() << '\n';
                }
            }
        }
    } else {
        auto ids = tokenize(vocab, text, count);
        int n = ids.size();
        Reference r(model, threads);
        if (cmd == "check")
            compare(b, r, ids, count, vocab);
        else if (cmd == "bench") {
            if (n <= 8)
                throw std::runtime_error("Benchmark needs more than eight prompt tokens");
            Tokens forced;
            auto *v = r.run(ids);
            for (int i = 0; i < count; ++i) {
                forced.push_back(argmax(v));
                v = r.run({&forced.back(), 1});
            }
            std::cout << "engine,round,prompt,decode,prefix,full_ms,decode_ms,reuse_ms,checksum\n";
            for (int round = -1; round < 5; ++round) {
#ifdef MICRO_GPU
                for (int j = 0; j < 2; ++j) {
                    if ((round+j) % 2)
                        measure(b, ids, forced, n-8, round, "micro");
                    else
                        measure(r, ids, forced, n-8, round, gpu_ref ? "llama-cuda" : "llama-cpu");
                }
#else
                for (int j = 0; j < 3; ++j) {
                    int which = (round + 3 + j) % 3;
                    ggml_dots = which == 1;
                    if (!which)
                        measure(r, ids, forced, n - 8, round, "llama.cpp");
                    else
                        measure(b, ids, forced, n - 8, round, ggml_dots ? "blood-ggml" : "blood-avx2");
                }
#endif
            }
        } else
            throw std::runtime_error("Unknown mode");
    }
    owner.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
