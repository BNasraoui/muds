#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p out
size=${1:-0.6B}
quant=Q8_0
repo=Qwen/Qwen3-$size-GGUF
case "$size" in
    0.6B)
        rev=23749fefcc72300e3a2ad315e1317431b06b590a
        sha=9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 ;;
    1.7B)
        rev=90862c4b9d2787eaed51d12237eafdfe7c5f6077
        sha=061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a ;;
    4B)
        rev=bc640142c66e1fdd12af0bd68f40445458f3869b
        sha=8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300 ;;
    8B)
        quant=${2:-${QUANT:-Q5_0}}
        rev=7c41481f57cb95916b40956ab2f0b139b296d974
        case "$quant" in
            Q5_0) sha=c034cdfb0ad5b3edc5cf4ac07bff3b1b214aa541e633b37191c19c3a7b119727 ;;
            Q4_K_M) sha=d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785 ;;
            *) echo "Choose Q5_0 or Q4_K_M" >&2; exit 1 ;;
        esac ;;
    30B)
        size=30B-A3B-Instruct-2507
        repo=unsloth/Qwen3-$size-GGUF
        quant=Q3_K_M
        rev=eea7b2be5805a5f151f8847ede8e5f9a9284bf77
        sha=e145c9d2f5d11c9583eb099aa75100b7ab943e77d5240c9a2cd936f81c89ef43 ;;
    *) echo "Usage: ./weights.sh [0.6B|1.7B|4B|8B [Q5_0|Q4_K_M]|30B]" >&2; exit 1 ;;
esac
file=Qwen3-$size-$quant.gguf
if [ ! -f "out/$file" ]; then
    curl -fL --retry 2 "https://huggingface.co/$repo/resolve/$rev/$file" -o "out/$file.part"
    printf '%s  %s\n' "$sha" "out/$file.part" | sha256sum -c -
    mv "out/$file.part" "out/$file"
else
    printf '%s  %s\n' "$sha" "out/$file" | sha256sum -c -
fi
