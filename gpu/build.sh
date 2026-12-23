#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
build=${LLAMA_BUILD:-"$PWD/out/build"}
cuda=${CUDA_PACKAGES:-"$PWD/out/cuda"}
if [ ! -f "$cuda/nvidia/cuda_nvrtc/include/nvrtc.h" ]; then
    uv pip install --target "$cuda" --no-deps nvidia-cuda-runtime-cu12==12.8.90 nvidia-cuda-nvrtc-cu12==12.8.93
fi
nv="$cuda/nvidia/cuda_nvrtc"
cxx=${CXX:-g++}
if [ ! -f out/kernels.o ] || [ gpu/kernels.cu -nt out/kernels.o ] || [ gpu/blocks.cuh -nt out/kernels.o ] || [ gpu/compile.cpp -nt out/kernels.o ] || [ gpu/shapes.hpp -nt out/kernels.o ]; then
    "$cxx" -std=c++20 -O2 -isystem "$nv/include" gpu/compile.cpp -L"$nv/lib" \
        -Wl,-rpath,"$nv/lib" -l:libnvrtc.so.12 -o out/compile-gpu
    out/compile-gpu
    (
        cd out
        ld -r -b binary k1024.cubin k2048.cubin k2560.cubin k4096.cubin -o kernels.o
        objcopy --rename-section .data=.rodata,alloc,load,readonly,data,contents kernels.o
    )
fi
(
    cd gpu
    blood build --release --opt 3 --emit staticlib --emit-header ../out/micro.h -o ../out/libmicro.a
)
"$cxx" -std=c++20 -O3 -march=native -Wall -Wextra -Werror -DMICRO_GPU \
    -Iout -isystem "$src/include" -isystem "$src/ggml/include" -isystem "$src/vendor" \
    -isystem "$cuda/nvidia/cuda_runtime/include" main.cpp out/libmicro.a out/kernels.o \
    -Wl,-z,noexecstack -L"$build/bin" -Wl,-rpath,'$ORIGIN/lib' -Wl,--no-as-needed \
    -lllama -lggml -lggml-base -lggml-cpu -lcuda -lpthread -ldl -lm -o "out/micro.new.$$"
mv -f "out/micro.new.$$" out/micro
