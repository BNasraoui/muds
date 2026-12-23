#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
cuda=${CUDA_PACKAGES:-"$PWD/out/cuda"}
if [ ! -f "$cuda/nvidia/cuda_nvrtc/include/nvrtc.h" ]; then
    uv pip install --target "$cuda" --no-deps nvidia-cuda-runtime-cu12==12.8.90 nvidia-cuda-nvrtc-cu12==12.8.93
fi
nv="$cuda/nvidia/cuda_nvrtc"
g++ -std=c++20 -O3 -Wall -Wextra -Werror -isystem "$src/ggml/include" -isystem "$src/vendor" \
    -isystem "$cuda/nvidia/cuda_runtime/include" -isystem "$nv/include" gpu-probe/probe.cpp \
    -L"$nv/lib" -Wl,-rpath,"$nv/lib" -l:libnvrtc.so.12 -lcuda \
    -Lout/lib -Wl,-rpath,'$ORIGIN/lib' -l:libggml-base.so.0 -o out/gpu-probe-bin
