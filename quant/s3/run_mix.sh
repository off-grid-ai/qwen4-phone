#!/bin/bash
# Mixed-bit build: stand-in (copy of the live r9 stand-in, experts replaced by mix_build.py), then judge at k8:
# ho60 + GSM8K/HumanEval/MBPP/IFEval + loops.   usage: run_mix.sh NAME "MIX SPEC"
set -o pipefail
N=$1; MIX=$2
Q=/home/admin1/nord-llm/quant; BE=/home/admin1/nord-llm/bench; PY=/home/admin1/ogad-action/venv/bin/python
F=/data/nord/k4/fq-$N.gguf
cd $Q
echo "== $N build $(date +%T) mix $MIX"
[ -f $F ] || cp /data/nord/quant/fq-r9c.gguf $F
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY s3/mix_build.py $F --mix "$MIX" --log logs/mix-$N.jsonl > logs/mix-$N.out 2>&1 || { echo "build failed"; exit 1; }
echo "== $N judge $(date +%T)"
W=$F READY=1 KS=8 TASKS=gsm8k,humaneval,mbpp,ifeval NGL=99 s3/judge_k4.sh $N x
cd $BE; .venv/bin/python score_ifeval.py $N-k8 2>&1 | grep ifeval
echo "== $N done $(date +%T)"
