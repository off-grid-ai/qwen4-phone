#!/bin/bash
# A/B quality check of two engine binaries: ho60 KLD vs Q8 logits, first KN chunks, all experts in RAM, 8 threads.
# usage: kldab.sh BIN_A BIN_B [KN=8]
P=/data/nord/pack/hf; KN=${3:-8}; O=/data/nord/desk/res
for b in $1 $2; do
  NORD_TOPK=8 KLDBASE=/data/nord/quant/ho60-q8-logits.bin KLDN=$KN taskset -c 0-15 $b -m $P/trunk-slim.gguf --experts $P/qwen4-experts-nvq2-v3hi.nvq \
    --nvq-rank $P/nvq-rank-chat.bin --nvq-hot 256 --dense $P/router-e256.gguf,$P/d4-hc.gguf,$P/d-qkv-iq4.gguf,$P/dense-qkv.gguf -t 8 --batch 64 --ctx 1024 \
    > $O/kldab-$(basename $b).log 2>&1
  echo "$(basename $b): $(grep KLDSUMMARY $O/kldab-$(basename $b).log)"
done
