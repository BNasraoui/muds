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
    joined|wave|width-joined)
        layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES -DMICRO_WHOLE -DMICRO_JOINED"
        if [ "$1" = wave ]; then layout="$layout -DMICRO_WAVE"; fi
        if [ "$1" = width-joined ]; then
            layout="$layout -DMICRO_WIDTH -DMICRO_WIDTH_KV -DMICRO_SLICE -DMICRO_SAMPLES -DMICRO_MULTI -DMICRO_ROUTED -DMICRO_FUSED"
        fi ;;
    width-kv) layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES -DMICRO_WIDTH -DMICRO_WIDTH_KV" ;;
    width-slice|width-expert|width-samples|width-multi|width-routed|width-fused)
        layout="-DMICRO_SMALL_RESULT -DMICRO_PLANES -DMICRO_WIDTH -DMICRO_WIDTH_KV -DMICRO_SLICE"
        case "$1" in
            width-samples) layout="$layout -DMICRO_SAMPLES" ;;
            width-multi) layout="$layout -DMICRO_SAMPLES -DMICRO_MULTI" ;;
            width-routed) layout="$layout -DMICRO_SAMPLES -DMICRO_MULTI -DMICRO_ROUTED" ;;
            width-fused) layout="$layout -DMICRO_SAMPLES -DMICRO_MULTI -DMICRO_ROUTED -DMICRO_FUSED" ;;
        esac ;;
esac
if [ "${1:-}" = child-dflash ]; then
    "$cuda/bin/nvcc" -O3 -std=c++20 -arch=sm_61 -DMICRO_CHILD_WIDTH -DMICRO_CHILD_DFLASH \
        -c results/qwen3-moe/kernels/moe_child_fast.cu -I"$src/include" -I"$src/ggml/include" -I"$src/ggml/src" -Iresults \
        -o out/moe-child-dflash.o
    "${CXX:-g++}" -O3 -std=c++20 -pthread \
        -DMICRO_CHILD -DMICRO_CHILD_ANY -DMICRO_CHILD_FAST -DMICRO_CHILD_WIDTH -DMICRO_WIDTH_KV -DMICRO_CHILD_DFLASH \
        results/qwen3-moe/kernels/moe.cpp out/moe-child-dflash.o \
        -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" -Iresults \
        -L"$build/bin" -L"$cuda/lib64" -L"$cuda/deps/nvidia/cublas/lib" \
        -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -lcudart -ldl \
        -Wl,-rpath-link,"$cuda/deps/nvidia/cublas/lib" \
        -Wl,-rpath,'$ORIGIN/gtx-build/bin:$ORIGIN/local/gtx-toolkit/lib64:$ORIGIN/local/gtx-toolkit/deps/nvidia/cublas/lib' \
        -o out/moe-child-dflash-server
    exit 0
fi
"$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 $layout -c results/qwen3-moe/kernels/moe_split.cu -o "$tmp.o"
compile() {
    "${CXX:-g++}" -O3 -std=c++20 -march=native -Wall -Wextra -Werror \
        -isystem "$src/include" -isystem "$src/ggml/include" -isystem "$src/ggml/src" -isystem "$src/vendor" \
        "$@" "$tmp.o" -L"$build/bin" -lllama -lggml -lggml-base -lggml-cpu \
        -L"$cuda/lib64" -lcudart -ldl -o "$tmp"
}
if [ -n "$layout" ] && [ "$1" != joined ] && [ "$1" != wave ] && [ "$1" != width-joined ]; then
    if [ "$1" = whole ]; then
        compile $layout -fopenmp results/qwen3-moe/tests/test_moe_whole.cpp
        "$tmp"
        mv "$tmp" out/test-moe-whole
        exit 0
    fi
    if [ "$1" = width-multi ] || [ "$1" = width-routed ] || [ "$1" = width-fused ]; then
        "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math $layout -I"$src/ggml/include" \
            --cudart shared results/qwen3-moe/tests/test_moe_multi.cu -o "$tmp"
    elif [ "$1" = width-slice ] || [ "$1" = width-expert ] || [ "$1" = width-samples ]; then
        compile results/qwen3-moe/tests/test_moe_slice.cpp
    elif [ "$1" = width-kv ]; then
        compile results/qwen3-moe/tests/test_moe_width_kv.cpp
    else
        compile $layout -isystem "$cuda/include" results/qwen3-moe/tests/test_moe_split.cpp
    fi
    "$tmp"
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math $layout -I"$src/ggml/include" \
        -c results/qwen3-moe/kernels/moe_gate.cu -o "$tmp.gate.o"
    compile $layout -DMICRO_SPLIT -fopenmp -Iout results/qwen3-moe/kernels/moe.cpp results/qwen3-moe/kernels/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" "out/moe-$1-server"
    exit 0
fi
if [ "${1:-}" = graph ]; then
    compile results/qwen3-moe/tests/test_moe_graph.cpp
    "$tmp"
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -DMICRO_GRAPH -use_fast_math -I"$src/ggml/include" \
        -c results/qwen3-moe/kernels/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -DMICRO_GRAPH -fopenmp -Iout -isystem "$cuda/include" \
        results/qwen3-moe/kernels/moe.cpp results/qwen3-moe/kernels/moe_split.cpp results/qwen3-moe/kernels/moe_graph.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" out/moe-graph-server
    exit 0
fi
if [ "${1:-}" = pages ] || [ "${1:-}" = rebalance ] || [ "${1:-}" = joined ] || [ "${1:-}" = wave ] || [ "${1:-}" = width-joined ]; then
    compile results/qwen3-moe/tests/test_moe_pages.cpp
    "$tmp"
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math $layout -DMICRO_PAGES -I"$src/ggml/include" \
        -c results/qwen3-moe/kernels/moe_gate.cu -o "$tmp.gate.o"
    compile $layout -DMICRO_SPLIT -DMICRO_MAP -DMICRO_PAGES -fopenmp -Iout -isystem "$cuda/include" \
        results/qwen3-moe/kernels/moe.cpp results/qwen3-moe/kernels/moe_split.cpp results/qwen3-moe/kernels/moe_pages.cpp "$tmp.gate.o" -l:libcuda.so.1 \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel -Wl,--export-dynamic-symbol=cudaMalloc \
        -Wl,--export-dynamic-symbol=cudaFree out/libdispatch.a -lpthread -lm
    mv "$tmp" "out/moe-$1-server"
    exit 0
fi
if [ "${1:-}" = map ]; then
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -I"$src/ggml/include" \
        -c results/qwen3-moe/kernels/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -DMICRO_MAP -fopenmp -Iout -isystem "$cuda/include" \
        results/qwen3-moe/kernels/moe.cpp results/qwen3-moe/kernels/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" out/moe-map-server
    exit 0
fi
if [ "${1:-}" = width ]; then
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -I"$src/ggml/include" \
        -c results/qwen3-moe/kernels/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -DMICRO_WIDTH -fopenmp -Iout results/qwen3-moe/kernels/moe.cpp results/qwen3-moe/kernels/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    mv "$tmp" out/moe-width
    exit 0
fi
compile results/qwen3-moe/tests/test_moe_neuron.cpp
"$tmp"
compile results/qwen3-moe/tests/test_moe_q3.cpp
"$tmp"
compile results/qwen3-moe/tests/test_moe_q4.cpp
"$tmp"
compile results/qwen3-moe/tests/test_moe_merge.cpp
"$tmp"
compile results/qwen3-moe/tests/test_moe_qkv_order.cpp
"$tmp"
compile -isystem "$cuda/include" results/qwen3-moe/tests/test_moe_split.cpp
"$tmp"
if [ "${1:-}" != test ]; then
    sh results/qwen3-moe/scripts/build_dispatch.sh
    compile results/qwen3-moe/kernels/moe.cpp
    mv "$tmp" out/moe-local-server
    # Only the GPU-resident path reproduces b8057's fast SiLU arithmetic.
    "$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_61 -use_fast_math -I"$src/ggml/include" \
        -c results/qwen3-moe/kernels/moe_gate.cu -o "$tmp.gate.o"
    compile -DMICRO_SPLIT -fopenmp -Iout results/qwen3-moe/kernels/moe.cpp results/qwen3-moe/kernels/moe_split.cpp "$tmp.gate.o" \
        -Wl,--export-dynamic-symbol=cudaLaunchKernel out/libdispatch.a -lpthread -lm
    python3 results/qwen3-moe/scripts/moe_split.py profile
    mv "$tmp" out/moe-split-server
fi
