#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
build=${LLAMA_BUILD:-"$PWD/out/build"}
cuda=${CUDA_PACKAGES:-"$PWD/out/cuda"}
tool=capture_neurons
flag=
case "$1" in
    --requests) tool=request_bench ;;
    --quality) tool=quality ;;
    --queries) tool=queries ;;
    --consumers)
        tool=consumers
        "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/consumers.cu -o out/consumers.cubin ;;
    --rows|--subdots|--joint)
        tool=row_bench
        flag=-DROW_BENCH
        "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/row_bench.cu -o out/row_bench.cubin ;;
    --map|--states) tool=map_trace ;;
    --bypass|--patch) tool=bypass ;;
    --screen-trace) tool=screen_trace ;;
    --screen)
        case "${2:-}" in
            --width=32|--width=64) ;;
            *) echo "Usage: $0 --screen --width=32|--width=64 [--decode] MODEL..." >&2; exit 2 ;;
        esac
        tool=conditional
        "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/screen.cu -o out/screen.cubin ;;
    --conditional)
        tool=conditional
        "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/conditional.cu -o out/conditional.cubin ;;
    --sweep) tool=vocab_sweep ;;
    --bench)
        tool=test_layout
        "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/skip.cu -o out/skip.cubin ;;
esac
wrap=-Wl,--wrap=micro_project
source=$tool
if [ "$tool" = row_bench ]; then source=conditional; fi
case "$tool" in screen_trace|bypass|consumers|quality|request_bench) wrap= ;; esac
"${CXX:-g++}" -std=c++20 -O3 -march=native -DMICRO_GPU -I. -Iout \
    -I"$src/include" -I"$src/ggml/include" -I"$src/vendor" \
    -I"$cuda/nvidia/cuda_runtime/include" $flag "results/$source.cpp" \
    out/libmicro.a out/kernels.o $wrap -Wl,-z,noexecstack \
    -L"$build/bin" -Wl,-rpath,'$ORIGIN/lib' -Wl,--no-as-needed \
    -lllama -lggml -lggml-base -lggml-cpu -lcuda -lpthread -ldl -lm -o "out/$tool"
if [ "$1" = --requests ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/request_bench.py "$@"
fi
if [ "$1" = --quality ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/quality.py "$@"
fi
if [ "$1" = --queries ]; then
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/consumers.py "$@"
fi
if [ "$1" = --consumers ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/consumers.py "$@"
fi
if [ "$1" = --joint ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/joint.py "$@" --bench
fi
if [ "$1" = --subdots ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/check_subdots.py "$@"
fi
if [ "$1" = --rows ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/check_reuse.py "$@"
fi
if [ "$tool" = bypass ]; then
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/reversals.py "$@"
fi
if [ "$1" = --states ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/check_map.py --states "$@"
fi
if [ "$1" = --map ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/check_map.py "$@"
fi
if [ "$1" = --screen-trace ]; then
    shift
    for model in "$@"; do
        "${PYTHON:-python3}" results/qwen3-dense/scripts/check_screen.py "$model"
    done
    exit
fi
if [ "$1" = --conditional ] || [ "$1" = --screen ]; then
    shift
    exec "${PYTHON:-python3}" results/qwen3-dense/scripts/check_conditional.py "$@"
fi
if [ "$1" = --sweep ]; then
    base=out/$(basename "$2" .gguf)-vocab
    out/vocab_sweep "$2" > "$base.json.tmp"
    mv "$base.json.tmp" "$base.json"
    out/vocab_sweep "$2" '<|im_start|>user
请用中文解释这些符号：🏔️🧗🏽‍♀️🌨️' > "$base-alt.json.tmp"
    mv "$base-alt.json.tmp" "$base-alt.json"
    exit
fi
if [ "$1" = --challenge ]; then
    base=out/$(basename "$2" .gguf)-challenge
    out/capture_neurons "$2" "$base.i8.tmp" --challenge "${3:-results/qwen3-dense/cases/challenge.json}" > "$base.json.tmp"
    mv "$base.i8.tmp" "$base.i8"
    mv "$base.json.tmp" "$base.json"
    exit
fi
ref=Qwen3-8B-Q4_K_M
for suffix in auto heldout; do
    fixture="$ref-$suffix-128.json"
    if [ ! -f "out/$fixture" ]; then cp "results/$fixture" out/; fi
done
if [ "$1" = --bench ]; then
    shift
    for model in "$@"; do
        base=out/$(basename "$model" .gguf)
        out/test_layout "$model" "$base-layout.u16" "out/$ref-heldout-128.json" > "$base-layout-bench.json.tmp"
        mv "$base-layout-bench.json.tmp" "$base-layout-bench.json"
    done
    exit
fi
for model in "$@"; do
    base=out/$(basename "$model" .gguf)-neurons
    out/capture_neurons "$model" "$base.i8.tmp" "out/$ref-auto-128.json" \
        "out/$ref-heldout-128.json" > "$base.json.tmp"
    mv "$base.i8.tmp" "$base.i8"
    mv "$base.json.tmp" "$base.json"
    echo "Captured $base.i8"
done
