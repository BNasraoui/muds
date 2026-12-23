#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p out/lib
LLAMA_SRC=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
LLAMA_BUILD=${LLAMA_BUILD:-"$PWD/out/build"}
if [ ! -d "$LLAMA_SRC" ]; then
    git clone --depth 1 -b b8057 https://github.com/ggml-org/llama.cpp.git "$LLAMA_SRC"
fi
test "$(git -C "$LLAMA_SRC" rev-parse HEAD)" = 684b36101c9eeb7e89c9e602f9ded05f1353a0c6
cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DGGML_CCACHE=OFF -DGGML_OPENMP=ON -DBUILD_SHARED_LIBS=ON
cmake --build "$LLAMA_BUILD" --target llama -j "${JOBS:-4}"
cp -L "$LLAMA_BUILD"/bin/libggml*.so.0 "$LLAMA_BUILD"/bin/libllama.so.0 out/lib/
cp "$LLAMA_SRC/LICENSE" out/LLAMA-LICENSE
blood build --release --opt 3 --emit staticlib --emit-header out/qwen.h -o out/libqwen.a
${CXX:-g++} -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror \
    -Iout -isystem "$LLAMA_SRC/include" -isystem "$LLAMA_SRC/ggml/include" -isystem "$LLAMA_SRC/vendor" \
    main.cpp out/libqwen.a -L"$LLAMA_BUILD/bin" -Wl,-rpath,'$ORIGIN/lib' \
    -Wl,--no-as-needed -lllama -lggml -lggml-base -lggml-cpu -lpthread -ldl -lm -o out/qwen
