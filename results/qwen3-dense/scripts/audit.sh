#!/bin/sh
# Run after gpu/build.sh. Accept paths relative to the experiment root.
set -eu
cd "$(dirname "$0")/.."
src=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
build=${LLAMA_BUILD:-"$PWD/out/build"}
cuda=${CUDA_PACKAGES:-"$PWD/out/cuda"}
for tool in redundancy reuse_first; do
    "${CXX:-g++}" -std=c++20 -O3 -march=native -DMICRO_GPU -I. -Iout \
        -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
        -I"$cuda/nvidia/cuda_runtime/include" "results/qwen3-dense/kernels/$tool.cpp" \
        out/libmicro.a out/kernels.o -Wl,--wrap=micro_project -Wl,-z,noexecstack \
        -L"$build/bin" -Wl,-rpath,'$ORIGIN/lib' -Wl,--no-as-needed \
        -lllama -lggml -lggml-base -lggml-cpu -lcuda -lpthread -ldl -lm -o "out/$tool"
done
for model in "$@"; do
    base=$(basename "$model" .gguf)
    for suffix in heldout auto; do
        fixture="$base-$suffix-128.json"
        if [ ! -f "out/$fixture" ]; then cp "results/qwen3-dense/cases/$fixture" out/; fi
    done
    python3 results/qwen3-dense/scripts/check_redundancy.py "$model"
    python3 results/qwen3-dense/scripts/summarize_redundancy.py "out/$base-redundancy.json"
    out/reuse_first "$model" "out/$base-heldout-128.json" "out/$base-auto-128.json" \
        > "out/$base-reuse-first.json"
    cat "out/$base-reuse-first.json"
done
