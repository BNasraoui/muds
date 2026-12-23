#!/bin/sh
set -eu
cd "$(dirname "$0")"
src=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
build=${LLAMA_BUILD:-"$PWD/out/build"}
test "$(git -C "$src" rev-parse HEAD)" = 684b36101c9eeb7e89c9e602f9ded05f1353a0c6
cmake -S "$src" -B "$build" -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build "$build" --target llama-bench -j "${JOBS:-4}"
# b8057 supports float32 KV in llama.cpp but misses it in the CLI parser.
# Compile one driver object with this extra spelling and use it for both.
sed '/^static ggml_type ggml_type_from_name.*{/a\    if (s == "f32") return GGML_TYPE_F32;' \
    "$src/tools/llama-bench/llama-bench.cpp" > out/bench-driver.cpp
cxx=${CXX:-g++}
set -- -Iout -isystem "$src/include" -isystem "$src/ggml/include" -isystem "$src/vendor"
"$cxx" -O3 -DNDEBUG -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DLLAMA_SHARED \
    -DLLAMA_USE_HTTPLIB -I"$src/common" "$@" -c out/bench-driver.cpp -o out/bench-driver.o
"$cxx" -std=c++20 -O3 -march=native -fopenmp -DQWEN_BENCH "$@" -c main.cpp -o out/adapter.o
if [ "${MICRO_GPU:-0}" = 1 ]; then
    cuda=${CUDA_PACKAGES:-"$PWD/out/cuda"}
    "$cxx" -std=c++20 -O3 -march=native -DMICRO_GPU -DQWEN_BENCH "$@" \
        -isystem "$cuda/nvidia/cuda_runtime/include" -c main.cpp -o out/micro-adapter.o
fi
set -- out/bench-driver.o "$build/common/libcommon.a" -L"$build/bin" -Wl,-rpath,'$ORIGIN/lib' \
    -Wl,--no-as-needed -lllama -lggml -lggml-cpu -lggml-base "$build/vendor/cpp-httplib/libcpp-httplib.a" \
    -lssl -lcrypto -lpthread -ldl -lm
"$cxx" "$@" -o out/cpu-llama-bench
set -- "$@" -Wl,--wrap=llama_model_load_from_file \
    -Wl,--wrap=llama_decode -Wl,--wrap=llama_memory_clear -Wl,--wrap=llama_free \
    -Wl,--wrap=llama_state_seq_get_size -Wl,--wrap=llama_state_seq_get_data \
    -Wl,--wrap=llama_state_seq_set_data
"$cxx" -fopenmp out/adapter.o out/libqwen.a "$@" -o out/blood-llama-bench
if [ "${MICRO_GPU:-0}" = 1 ]; then
    "$cxx" out/micro-adapter.o out/libmicro.a out/kernels.o -Wl,-z,noexecstack "$@" -lcuda -o out/micro-llama-bench
fi
