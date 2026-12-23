#!/bin/bash
# usage: [KS="4 5 6"] [NGL=99] [NOBENCH=1] [SHX=side.gguf] judge_k4.sh NAME ROUTER.gguf [EXPERTS.nvq [KEEP.json N]]
#   For each k in KS: ho60 KLD + GSM8K/HumanEval/loops on a llama.cpp stand-in of the phone build run at k experts.
# Work file /home/admin1/nord-k4/fq-work.gguf: a copy of /data/nord/quant/fq-r9c.gguf (phone r9 stand-in, v3hi), reused
# by every candidate. Each candidate overwrites all routers + shared gates and all experts (v3hi when no .nvq is given).
# ROUTER/.nvq must be the 256-slot exports. With KEEP.json N (or SHX) the work file is then rewritten to N experts per
# layer: KEEP.json prunes W in place (prune_inplace.py) and deletes it at the end; SHX writes a new fq-NAME.gguf.
set -o pipefail
N=$1; RG=$2; NV=$3; KJ=$4; KN=$5
PY=/home/admin1/ogad-action/venv/bin/python
Q=/home/admin1/nord-llm/quant; BE=/home/admin1/nord-llm/bench
W=${W:-/home/admin1/nord-k4/fq-work.gguf}
if [ -z "$READY" ]; then   # READY=1: W already holds this candidate's routers + experts
  [ -f $W ] || cp /data/nord/quant/fq-r9c.gguf $W
  $PY $Q/s3/apply_router.py $RG $W || exit 1
  NVQ=${NV:-/data/nord/quant/qwen4-experts-nvq2-v3hi.nvq}
  $PY $Q/nvq_to_fq.py $NVQ $W > $Q/logs/fq-$N.out 2>&1 || { echo "nvq_to_fq failed"; exit 1; }
fi
FQ=$W
if [ -n "$SHX" ]; then FQ=/home/admin1/nord-k4/fq-$N.gguf; $PY $Q/s3/prune_keep.py $W ${KJ:--} $FQ ${KN:-256} --shexp $SHX > $Q/logs/prune-$N.out 2>&1 || { echo "prune failed"; exit 1; }
elif [ -n "$KJ" ]; then $PY $Q/s3/prune_inplace.py $W $KJ > $Q/logs/prune-$N.out 2>&1 || { echo "prune failed"; exit 1; }; fi   # no extra disk; consumes W
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
R=/data/home/ogad-action/llama-bin/rt/cudart-llama-b12415-bin-ubuntu-cuda-12.8-x64
PORT=${PORT:-8292}
for k in ${KS:-4}; do
  KO="--override-kv qwen4exp.expert_used_count=int:$k"
  echo "== $N-k$k ho60"; cd $Q; NGL=${NGL:-99} NEED=${NEED:-1} ./run_kld_ho.sh $FQ $N-k$k 16 $KO
  [ -n "$NOBENCH" ] && continue
  echo "== $N-k$k bench"
  LD_LIBRARY_PATH=$B:$R $B/llama-server -m $FQ --host 127.0.0.1 --port $PORT -ngl ${NGL:-99} -t 16 -tb 16 -np 8 -c 32768 \
    --no-mmproj --jinja --temp 0 --top-k 1 --seed 1234 $KO > $BE/logs/server-$N-k$k.log 2>&1 &
  SP=$!
  for i in $(seq 600); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $SP || { echo "server died"; exit 1; }; sleep 2; done
  cd $BE; $PY run.py $N-k$k --port $PORT --tasks ${TASKS:-gsm8k,humaneval} 2>&1 | tail -4
  kill $SP; wait $SP 2>/dev/null
  python3 loops.py $N-k$k
done
[ -n "$SHX" ] && rm -f $FQ
[ -n "$KJ" ] && rm -f $W   # pruned in place: the next candidate re-copies the stand-in
exit 0
