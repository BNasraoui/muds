#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/out/local/blood:$PATH"
(
    cd results/qwen3-moe/kernels/dispatch
    blood build --release --opt 3 --emit staticlib \
        --emit-header ../../out/dispatch.h -o ../../out/libdispatch.a
)
"${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra -Werror -Iout results/qwen3-moe/tests/test_dispatch.cpp \
    out/libdispatch.a -ldl -lpthread -lm -o out/test-dispatch
out/test-dispatch
