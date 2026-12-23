#!/bin/bash
# C192 chain v2: once the GPU has room for full offload (-ngl 99, ~55 GB), stop the slow partial-offload k4 bench,
# resume k4 (GSM8K/HumanEval/MBPP/IFEval, run.py skips done ids), then full k8 set, then full k6 set; then delete the stand-in.
Q=/home/admin1/nord-llm/quant; BE=/home/admin1/nord-llm/bench
PY=/home/admin1/ogad-action/venv/bin/python
W=/home/admin1/nord-k4/fq-work.gguf
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
R=/data/home/ogad-action/llama-bin/rt/cudart-llama-b12415-bin-ubuntu-cuda-12.8-x64
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
# room for full offload counting the 23 GB the partial server frees when stopped
until [ $(( $(free_mb) + 23000 )) -ge 62000 ]; do sleep 30; done
echo "== switch to full offload $(date +%T), free $(free_mb) MiB"
pkill -f "judge_k4.sh k4c192"; pkill -f "run.py k4c192-k4"; pkill -f "llama-server -m $W"; pkill -f "llama-perplexity -m $W"; sleep 10
LD_LIBRARY_PATH=$B:$R $B/llama-server -m $W --host 127.0.0.1 --port 8292 -ngl 99 -t 16 -tb 16 -np 8 -c 32768 \
  --no-mmproj --jinja --temp 0 --top-k 1 --seed 1234 --override-kv qwen4exp.expert_used_count=int:4 > $BE/logs/server-k4c192-k4c.log 2>&1 &
SP=$!
for i in $(seq 600); do curl -sf http://127.0.0.1:8292/health >/dev/null && break; kill -0 $SP || { echo "server died"; exit 1; }; sleep 2; done
cd $BE; $PY run.py k4c192-k4 --port 8292 --tasks gsm8k,humaneval,mbpp,ifeval 2>&1 | grep -E "%|outputs"
kill $SP; wait $SP 2>/dev/null
.venv/bin/python score_ifeval.py k4c192-k4 2>&1 | grep ifeval
python3 loops.py k4c192-k4
echo "== k4 done $(date +%T); k8 then k6, full set"
cd $Q; READY=1 KS="8  " TASKS=gsm8k,humaneval,mbpp,ifeval NGL=99 s3/judge_k4.sh k4c192 x
cd $BE; for k in 8  ; do .venv/bin/python score_ifeval.py k4c192-k$k 2>&1 | grep ifeval; done
rm -f $W
echo "chain done $(date +%T)"
