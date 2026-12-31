#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
src=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
build=${LLAMA_BUILD:-"$PWD/out/build"}
cuda=${CUDA_PACKAGES:-"$PWD/out/cuda"}
if [ "${1:-}" = --general-kernels ]; then
    mkdir -p out/long
    "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/fan.cu -o out/fan.cubin
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -cubin -DMICRO_LONG -DSHORT_ATTN \
        -DHIDDEN=4096 -DHEADS=32 -DFF=12288 -DQ5=1 results/qwen3-dense/kernels/attention.cu -o out/long/grouped.cubin
fi
if [ "${1:-}" = --long-kernels ]; then
    mkdir -p out/long
    compile() {
        dst=$1
        shift
        "${NVCC:-nvcc}" -std=c++17 -DMICRO_LONG -O3 -arch=sm_61 -cubin "$@" -o "out/long/$dst.cubin"
    }
    attention() {
        compile "$@" -DHIDDEN=4096 -DHEADS=32 -DFF=12288 -DQ5=1 results/qwen3-dense/kernels/attention.cu
    }
    attention attention4096 -DSHORT_ATTN
    compile attention1024 -DSHORT_ATTN -DHIDDEN=1024 -DHEADS=16 -DFF=3072 -DQ5=0 results/qwen3-dense/kernels/attention.cu
    attention short4096 -DSHORT_ATTN
    cp out/long/short4096.cubin out/long/short_fork.cubin
    attention tree -DTARGET_FORK
    attention siblings -DSHORT_ATTN -DTARGET_FORK -DSIBLINGS
    compile flash3 results/qwen3-dense/kernels/flash.cu
    compile context -DCONTEXT_TEST results/qwen3-dense/kernels/fast_tiles.cu
    exit 0
fi
long=
if [ "${1:-}" = --long ]; then
    long=1
    shift
    case "${1:-}" in --flash|--fork|--quality|--attention|--general|--general-fork|--test-draft|--proposer|--proposer-fork|--collect) ;; *) exit 2 ;; esac
fi
if [ "${1:-}" = --tiles ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/fast_tiles.cubin
fi
if [ "${1:-}" = --draft ]; then
    exec "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/draft.cu -o out/draft.cubin
fi
if [ "${1:-}" = --block ]; then
    exec "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/flash.cu -o out/flash3.cubin
fi
if [ "${1:-}" = --carry ]; then
    exec "${NVCC:-nvcc}" -O3 -arch=sm_61 -cubin results/qwen3-dense/kernels/carry.cu -o out/carry.cubin
fi
if [ "${1:-}" = --shuffle ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DSHUFFLE_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/shuffle.cubin
fi
if [ "${1:-}" = --stage ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DSTAGE_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/stage.cubin
fi
if [ "${1:-}" = --panel ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DPANEL_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/panel.cubin
fi
if [ "${1:-}" = --narrow ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DNARROW_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/narrow.cubin
fi
if [ "${1:-}" = --shared-tail ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DSHARED_TAIL -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/shared_tail.cubin
fi
if [ "${1:-}" = --fused ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DFUSED_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/fused.cubin
fi
if [ "${1:-}" = --occupy ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DOCCUPY_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/occupy.cubin
fi
if [ "${1:-}" = --draft-panel ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DDRAFT_PANEL -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/draft_panel.cubin
fi
if [ "${1:-}" = --draft8 ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DDRAFT_PANEL -DHALF_PANEL -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/draft8.cubin
fi
if [ "${1:-}" = --vocab ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DVOCAB_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/vocab.cubin
fi
if [ "${1:-}" = --context ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DCONTEXT_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/context.cubin
fi
if [ "${1:-}" = --short-fork ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DSHORT_ATTN -DHIDDEN=4096 -DHEADS=32 -DFF=12288 -DQ5=1 -cubin results/qwen3-dense/kernels/attention.cu -o out/short_fork.cubin
fi
if [ "${1:-}" = --siblings ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DSHORT_ATTN -DTARGET_FORK -DSIBLINGS -DHIDDEN=4096 -DHEADS=32 -DFF=12288 -DQ5=1 -cubin results/qwen3-dense/kernels/attention.cu -o out/siblings.cubin
fi
if [ "${1:-}" = --tune ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DTUNE -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/tune.cubin
fi
if [ "${1:-}" = --biased ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DBIASED_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/biased.cubin
fi
if [ "${1:-}" = --butter ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DBUTTER_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/butter.cubin
fi
if [ "${1:-}" = --five ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DFIVE_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/five.cubin
fi
if [ "${1:-}" = --heads ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DHEAD_TEST -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/heads.cubin
fi
if [ "${1:-}" = --tree ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DTARGET_FORK -DHIDDEN=4096 -DHEADS=32 -DFF=12288 -DQ5=1 -cubin results/qwen3-dense/kernels/attention.cu -o out/tree.cubin
fi
if [ "${1:-}" = --group ]; then
    exec "${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_61 -DWIDE_KERNELS -cubin results/qwen3-dense/kernels/fast_tiles.cu -o out/grouped.cubin
fi
name=accelerated
source=request_bench
flags="-DMICRO_WIDE -Wl,--wrap=micro_project -Wl,--wrap=micro_last_token -Wl,--wrap=micro_attend"
flags="$flags -Wl,--wrap=micro_rotate_cache -Wl,--wrap=micro_rms -Wl,--wrap=micro_swiglu"
if [ "${1:-}" = --probe ]; then
    name=tile_probe
    source=tile_probe
    flags=
fi
if [ "${1:-}" = --profile ]; then name=wide_profile; source=wide_profile; fi
if [ "${1:-}" = --fork ]; then name=check_fork; source=check_fork; fi
if [ "${1:-}" = --general-fork ]; then name=check_general; source=check_fork; fi
if [ "${1:-}" = --proposer-fork ]; then name=check_proposer; source=check_fork; fi
if [ "${1:-}" = --general ]; then name=general_server; flags="$flags -DMICRO_FLASH"; fi
if [ "${1:-}" = --proposer ]; then name=proposer_server; flags="$flags -DMICRO_FLASH"; fi
if [ "${1:-}" = --collect ] && [ -n "$long" ]; then
    name=collect_draft
    flags="$flags -DMICRO_FLASH -DMICRO_COLLECT"
fi
if [ "${1:-}" = --quality ] && [ -n "$long" ]; then name=quality; source=quality; flags=; fi
if [ "${1:-}" = --test-fused ]; then name=check_fused; source=check_fused; fi
if [ "${1:-}" = --flash ] || [ "${1:-}" = --trace ] || [ "${1:-}" = --test-draft ]; then
    name=flash_server
    if [ "$1" = --trace ]; then name=flash_trace; fi
    if [ "$1" = --test-draft ]; then name=test_draft_tiles; source=test_draft_tiles; fi
    flags="$flags -DMICRO_FLASH"
fi
if [ "${1:-}" = --attention ]; then name=check_attention; source=check_attention; flags=; fi
if [ "${1:-}" = --lexicon ]; then
    "${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra -Werror -isystem "$src/include" -isystem "$src/ggml/include" \
        results/qwen3-dense/kernels/lexicon.cpp -L"$build/bin" -Wl,-rpath,'$ORIGIN/lib' -lllama -o out/lexicon
    exec out/lexicon out/Qwen3-8B-Q5_0.gguf /usr/lib/python3.12/*.py >out/stdlib.ids
fi
if [ -n "$long" ]; then
    flags="$flags -DMICRO_LONG"
    name="${name}_long"
fi
"${CXX:-g++}" -std=c++20 -O3 -march=native -DMICRO_GPU -I. -Iout \
    -isystem "$src/include" -isystem "$src/ggml/include" -isystem "$src/vendor" \
    -isystem "$cuda/nvidia/cuda_runtime/include" -Wall -Wextra -Werror $flags "results/$source.cpp" \
    out/libmicro.a out/kernels.o -Wl,-z,noexecstack \
    -L"$build/bin" -Wl,-rpath,'$ORIGIN/lib' -Wl,--no-as-needed \
    -lllama -lggml -lggml-base -lggml-cpu -lcuda -lpthread -ldl -lm -o "out/$name"
