#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=${LLAMA_SRC:-out/llama.cpp}
build=${LLAMA_BUILD:-out/gtx-build}
export LD_LIBRARY_PATH="$build/bin:$PWD/out/local/gtx-toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
tmp=out/moe.$$
trap 'rm -f "$tmp"' EXIT
"${CXX:-g++}" -O3 -std=c++20 -march=native -Wall -Wextra -Werror \
    -isystem "$src/include" -isystem "$src/ggml/include" -isystem "$src/vendor" \
    results/qwen3-moe/kernels/moe.cpp -L"$build/bin" -lllama -lggml -lggml-base -lggml-cpu -o "$tmp"
mv "$tmp" out/moe
