#!/bin/bash
# Host identity check for NVQ3: the same experts as an NVQ2 file and as an NVQ3 repack (quant/nvq3_pack.py) must give
# bit-identical in-engine KLD stats (PPL, mean KLD, same top) on ho60.
# usage: tools/nvq3_identity.sh IN.nvq2 IN.nvq3 [KLDN]
set -e
cd "$(dirname "$0")/.."
N2=$1; N3=$2; KN=${3:-2}
D=/data/nord; O=$(mktemp -d)
ARGS="-m $D/nord-v0-e192.gguf --nvq-rank $D/quant/nvq-rank-chat.bin --nvq-hot 192 -t ${T:-8} --ctx 4096 \
 --dense $D/router-e256.gguf,$D/dq/d4-hc.gguf,$D/dq/d-qkv-iq4.gguf,$D/pack/hf/dense-qkv.gguf"
for f in $N2 $N3; do
  KLDBASE=$D/quant/ho60-q8-logits.bin KLDN=$KN ./nord-host $ARGS --experts $f 2>&1 | grep -iE "kld|ppl|same|arena|error|NVQ" | tee $O/$(basename $f).txt
done
for f in $N2 $N3; do grep -q KLDSUMMARY $O/$(basename $f).txt || { echo "no KLDSUMMARY for $f"; exit 1; }; done
if diff <(grep KLDSUMMARY $O/$(basename $N2).txt) <(grep KLDSUMMARY $O/$(basename $N3).txt); then
  echo "IDENTICAL"; else echo "DIFFERENT"; exit 1; fi
