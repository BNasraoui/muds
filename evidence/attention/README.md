# Attention measurements

`original.zip`, `paired.zip` and `optimized.zip` contain the original,
parallel paired-head and contiguous-cache source trees. Extract into
separate directories. The final variant includes both changes.

`before.csv`, `paired.csv` and `contiguous.csv` are the corresponding
AVX2 stage profiles. Full prompt and last-eight replay totals are in
milliseconds. Decode is milliseconds per step, averaged over 32 steps.
The remaining CSVs are end-to-end `bench.py` trials (decode_ms is the
total for 32 steps). See the optimized source README for the methodology.

To reproduce the profile, run `./build.sh` in each extracted `qwen-blood/`
directory. Set `profile` to the absolute path of the included `profile.cpp`
and `model` to the absolute path of the verified Q8_0 model. From each
`qwen-blood/`:

```sh
src=${LLAMA_SRC:-"$PWD/out/llama.cpp"}
build=${LLAMA_BUILD:-"$PWD/out/build"}
g++ -std=c++20 -O3 -march=native -fopenmp -I. -Iout -isystem "$src/include" \
  -isystem "$src/ggml/include" -isystem "$src/vendor" "$profile" out/libqwen.a \
  -Wl,--wrap=qwen_mul -L"$build/bin" -Wl,-rpath,'$ORIGIN/lib' -Wl,--no-as-needed \
  -lllama -lggml -lggml-base -lggml-cpu -lpthread -ldl -lm -o out/profile
```

Use the Python invocation below to preserve the final newline of the long
prompt exactly. Compare `out/logits.bin` between variants with `cmp`.

```sh
taskset -c 0-3 python3 - "$model" <<'PY'
import subprocess, sys
from prompts import coding, long_prompt
subprocess.run(["out/profile", sys.argv[1], "out/logits.bin", coding, long_prompt], check=True)
PY
```
