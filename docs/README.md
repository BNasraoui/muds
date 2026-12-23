# Micro docs

Open `docs/index.html` directly in your browser. The site has no build step,
server or remote dependencies. From a checkout you can also run
`python3 -m http.server 8000 --directory docs` and open
[localhost:8000](http://localhost:8000/).

## Getting started

- [Build for the GTX 1070](../gpu/README.md#build-and-verify)
- [Download weights and run your first prompt](../gpu/README.md)
- [CLI options](../ask)

## Runtime

- [Greedy and speculative decoding](../gpu/README.md#speculative-decoding-8b)
- [Warm sessions and prefix reuse](../gpu/README.md)
- [Blood's GPU schedule](../gpu/forward.blood)
- [Verify recorded outputs](../evidence/README.md)

## Benchmarks

- [Stock CUDA llama.cpp and Micro](../evidence/stock-v1/README.md)
- [Multi-path verification](../results/accelerated.md)
- [2K context and adaptive verification](../results/serving.md)
- [SGLang on an NVIDIA L4](../evidence/sglang-l4-v1/README.md)
