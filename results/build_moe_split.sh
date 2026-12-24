#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=${LLAMA_SRC:-out/llama.cpp}
build=${LLAMA_BUILD:-out/gtx-build}
cuda=${CUDA_HOME:-$PWD/out/local/gtx-toolkit}
export LD_LIBRARY_PATH="$build/bin:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
tmp=out/moe-split.$$
trap 'rm -f "$tmp" "$tmp.o" "$tmp.gate.o"' EXIT
layout=
case "${1:-}" in
    planes) layout=-DMICRO_PLANES ;;
    narrow) layout=-DMICRO_SMALL_RESULT ;;
    narrow-planes) layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES" ;;
    whole) layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES -DMICRO_WHOLE" ;;
    joined|wave)
        layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES -DMICRO_WHOLE -DMICRO_JOINED"
        if [ "$1" = wave ]; then layout="$layout -DMICRO_WAVE"; fi ;;
    width-kv) layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES -DMICRO_WIDTH -DMICRO_WIDTH_KV" ;;
    width-slice|width-expert|width-samples|width-multi)
        layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES -DMICRO_WIDTH -DMICRO_WIDTH_KV -DMICRO_SLICE"
        if [ "$1" = width-samples ] || [ "$1" = width-multi ]; then layout="$layout -DMICRO_SAMPLES"; fi
        if [ "$1" = width-multi ]; then layout="$layout -DMICRO_MULTI"; fi ;;
esac
"$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 $layout -c results/moe_split.cu -o "$tmp.o"
compile() {
    "${CXX:-g++}" -O3 -std=c++20 -march=native -Wall -Wextra -Werror \
        -isystem "$src/include" -isystem "$src/ggml/include" -isystem "$src/ggml/src" -isystem "$src/vendor" \
        "$@" "$tmp.o" -L"$build/bin" -lllama -lggml -lggml-base -lggml-cpu \
        -L"$cuda/lib64" -lcudart -ldl -o "$tmp"
}
if [ -n "$layout" ] && [ "$1" != joined ] && [ "$1" != wave ]; then
    if [ "$1" = whole ]; then
        compile $layout -fopenmp results/test_moe_whole.cpp
        "$tmp"
        mv "$tmp" out/test-moe-whole
        exit 0
    fi
    if [ "$1" = width-multi ]; then
        "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -DMICRO_MULTI -I"$src/ggml/include" \
            --cudart shared results/test_moe_multi.cu -o "$tmp"
    elif [ "$1" = width-slice ] || [ "$1" = width-expert ] || [ "$1" = width-samples ]; then
        compile results/test_moe_slice.cpp
    elif [ "$1" = width-kv ]; then
        compile results/test_moe_width_kv.cpp
    else
        compile $layout -isystem "$cuda/include" results/test_moe_split.cpp
    fi
    "$tmp"
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math $layout -I"$src/ggml/include" \
        -c results/moe_gate.cu -o "$tmp.gate.o"
    compile $layout -DMICRO_SPLIT -fopenmp -Iout results/moe.cpp results/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" "out/moe-$1-server"
    exit 0
fi
if [ "${1:-}" = graph ]; then
    compile results/test_moe_graph.cpp
    "$tmp"
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -DMICRO_GRAPH -use_fast_math -I"$src/ggml/include" \
        -c results/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -DMICRO_GRAPH -fopenmp -Iout -isystem "$cuda/include" \
        results/moe.cpp results/moe_split.cpp results/moe_graph.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" out/moe-graph-server
    exit 0
fi
if [ "${1:-}" = pages ] || [ "${1:-}" = rebalance ] || [ "${1:-}" = joined ] || [ "${1:-}" = wave ]; then
    compile results/test_moe_pages.cpp
    "$tmp"
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -DMICRO_PAGES -I"$src/ggml/include" \
        -c results/moe_gate.cu -o "$tmp.gate.o"
    compile $layout -DMICRO_SPLIT -DMICRO_MAP -DMICRO_PAGES -fopenmp -Iout -isystem "$cuda/include" \
        results/moe.cpp results/moe_split.cpp results/moe_pages.cpp "$tmp.gate.o" -l:libcuda.so.1 \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel -Wl,--export-dynamic-symbol=cudaMalloc \
        -Wl,--export-dynamic-symbol=cudaFree out/libdispatch.a -lpthread -lm
    mv "$tmp" "out/moe-$1-server"
    exit 0
fi
if [ "${1:-}" = map ]; then
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -I"$src/ggml/include" \
        -c results/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -DMICRO_MAP -fopenmp -Iout -isystem "$cuda/include" \
        results/moe.cpp results/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" out/moe-map-server
    exit 0
fi
if [ "${1:-}" = width ]; then
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -I"$src/ggml/include" \
        -c results/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -DMICRO_WIDTH -fopenmp -Iout results/moe.cpp results/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" out/moe-width
    exit 0
fi
compile results/test_moe_neuron.cpp
"$tmp"
compile results/test_moe_q3.cpp
"$tmp"
compile results/test_moe_q4.cpp
"$tmp"
compile results/test_moe_merge.cpp
"$tmp"
compile results/test_moe_qkv_order.cpp
"$tmp"
compile -isystem "$cuda/include" results/test_moe_split.cpp
"$tmp"
if [ "${1:-}" != test ]; then
    sh results/build_dispatch.sh
    compile results/moe.cpp
    mv "$tmp" out/moe-local-server
    # Only the GPU-resident path reproduces b8057's fast SiLU arithmetic.
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -I"$src/ggml/include" \
        -c results/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -fopenmp -Iout results/moe.cpp results/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    python3 results/moe_split.py profile
    mv "$tmp" out/moe-split-server
fi
