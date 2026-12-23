// Link the upstream llama-bench driver against Blood. standard.py runs one
// model, one test and one sequence per process. The driver still owns token
// generation, warmup, timing, depth setup, repetition and reporting.
#include <cstring>
#include <memory>

static std::unique_ptr<Blood> engine;

extern "C" {
llama_model *__real_llama_model_load_from_file(const char *, llama_model_params);
llama_model *__wrap_llama_model_load_from_file(const char *path, llama_model_params params) {
    auto *model = __real_llama_model_load_from_file(path, params);
    if (model)
        engine = std::make_unique<Blood>(path);
    return model;
}

int32_t __wrap_llama_decode(llama_context *ctx, llama_batch input) {
    if (!input.token || input.pos || input.seq_id || input.n_tokens <= 0)
        return -1;
#ifdef MICRO_GPU
    (void)ctx;
    engine->predict({input.token, size_t(input.n_tokens)});
#else
    omp_set_num_threads(llama_n_threads(ctx));
    engine->run({input.token, size_t(input.n_tokens)});
#endif
    return 0;
}

void __wrap_llama_memory_clear(llama_memory_t, bool clear_data) {
    assert(!clear_data);
    if (engine->length)
        std::cerr << "Blood length: " << engine->length << '\n';
    engine->rewind(0);
}

// llama-bench restores the depth before starting the clock. Copy the valid
// part of each head, since positions for each head are stored contiguously.
size_t kv_heads() {
#ifdef MICRO_GPU
    return 8 * engine->shape.layers;
#else
    return 8 * 28;
#endif
}
size_t bytes_per_position() { return 2 * kv_heads() * 128 * sizeof(float); }
size_t __wrap_llama_state_seq_get_size(llama_context *, llama_seq_id id) {
    assert(id == 0);
    return bytes_per_position() * engine->length;
}
size_t __wrap_llama_state_seq_get_data(llama_context *, uint8_t *dst, size_t size, llama_seq_id id) {
    assert(id == 0 && size == bytes_per_position() * engine->length);
    const size_t bytes = engine->length * 128 * sizeof(float);
    for (auto *cache : {&engine->keys, &engine->values})
        for (size_t h = 0; h < kv_heads(); ++h) {
#ifdef MICRO_GPU
            cuda_check(cuMemcpyDtoH(dst, *cache + h * context_len * 128 * sizeof(float), bytes));
#else
            std::memcpy(dst, cache->data() + h * context_len * 128, bytes);
#endif
            dst += bytes;
        }
    return size;
}
size_t __wrap_llama_state_seq_set_data(llama_context *, const uint8_t *src, size_t size, llama_seq_id id) {
    assert(id == 0 && size % bytes_per_position() == 0 && size <= context_len * bytes_per_position());
    engine->length = size / bytes_per_position();
    const size_t bytes = engine->length * 128 * sizeof(float);
    for (auto *cache : {&engine->keys, &engine->values})
        for (size_t h = 0; h < kv_heads(); ++h) {
#ifdef MICRO_GPU
            cuda_check(cuMemcpyHtoD(*cache + h * context_len * 128 * sizeof(float), src, bytes));
#else
            std::memcpy(cache->data() + h * context_len * 128, src, bytes);
#endif
            src += bytes;
        }
    return size;
}

void __real_llama_free(llama_context *);
void __wrap_llama_free(llama_context *ctx) {
    std::cerr << "Blood length: " << engine->length << '\n';
    engine.reset();
    __real_llama_free(ctx);
}
}
