#!/bin/bash
# Engine-level profile of one real SAM prompt (step-prompt.ids, 1116 tokens) + 64 generated tokens, CPU AVX2, 16 threads.
# usage: prof.sh NAME HOT RANK CAP(3500M|none) [BATCH=128] [extra engine args]
N=$1; HOT=$2; RANK=$3; CAP=$4; BATCH=${5:-128}; shift 5
P=/data/nord/pack/hf; O=/data/nord/desk/res
/home/admin1/ogad-action/venv/bin/python /data/nord/desk/evict.py $P/*.gguf $P/*.nvq | tail -1 > $O/prof-$N.cache
CMD=(${NBIN:-/data/nord/desk/nord/nord-avx2} -m $P/trunk-slim.gguf --experts $P/qwen4-experts-nvq2-v3hi.nvq --nvq-rank $RANK --nvq-hot $HOT
     --dense $P/router-e256.gguf,$P/d4-hc.gguf,$P/d-qkv-iq4.gguf,$P/dense-qkv.gguf --mtp $P/nord-mtp-h4s300.gguf --mtp-experts $P/mtp2-exp-q2r.gguf
     --vocab $P/nord-draft-vocab.bin -t 16 --batch $BATCH --ctx 4096 --stop 248046 --prompt /data/nord/desk/step-prompt.ids --bench 64 --sweep 0:10:1:0:0.9 "$@")
PROPS=(-p MemorySwapMax=0 -p IOAccounting=yes); [ "$CAP" != none ] && PROPS+=(-p MemoryMax=$CAP)
UNIT=prof-$N-$$
systemd-run --user --unit=$UNIT -q --wait --collect "${PROPS[@]}" --setenv=NORD_TOPK=8 --setenv=NORD_PROF=1 --setenv=NORD_GROUP=${NORD_GROUP:-1} \
  -p StandardOutput=file:$O/prof-$N.log -p StandardError=file:$O/prof-$N.err \
  /usr/bin/time -v taskset -c 0-15 "${CMD[@]}"
grep -E "prompt|PREFILLPROF|tokens/s|tok/s|majflt|dsteps|accepted" $O/prof-$N.log | head -12
grep -E "Maximum resident|Elapsed|Major" $O/prof-$N.err
cat $O/prof-$N.cache
