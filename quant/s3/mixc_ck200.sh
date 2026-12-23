#!/bin/bash
# Kill-fast check for the mixC distillation: once a checkpoint at step >= 200 is exported, apply it to a copy of the
# pre-distill stand-in and score ho60 chunks 1-10 (all on the clean split) at 8 experts. Compare with the same 10 chunks of
# the live build and of mixC before distillation (running means at chunk 10 in their logs).
# Stop rule (coordinator): if KLD has not moved at least halfway from pre toward live, stop the run.
Q=/home/admin1/nord-llm/quant; K=/data/nord/k4; PY=/home/admin1/ogad-action/venv/bin/python
cd $Q
until grep -q '"event": "export", "step": [2-9][0-9][0-9]' logs/k8mixC.jsonl 2>/dev/null; do
  pgrep -f "s3/train_k4.py $K/mixC.nvq3" >/dev/null || { echo "training ended before step 200"; exit 1; }
  sleep 30
done
ST=$(grep '"event": "export"' logs/k8mixC.jsonl | tail -n 1 | grep -o '"step": [0-9]*' | grep -o '[0-9]*')
echo "== checkpoint step $ST $(date +%T)"
cp $K/k8mixC.nvq3 $K/k8mixC-ck.nvq3; cp $K/k8mixC.gguf $K/k8mixC-ck.gguf
cp $K/fq-mixC.gguf $K/fq-mixC-ck.gguf
$PY s3/nvq3_apply.py $K/k8mixC-ck.nvq3 $K/fq-mixC-ck.gguf > /dev/null && $PY s3/apply_router.py $K/k8mixC-ck.gguf $K/fq-mixC-ck.gguf
./run_kld_ho.sh $K/fq-mixC-ck.gguf mixC-ck$ST-k8 16 --chunks 10 --override-kv qwen4exp.expert_used_count=int:8
for f in r9v3hi mixC-pre-k8 mixC-ck$ST-k8; do
  printf "%-16s first 10 chunks: " $f; grep -E "^ +10 " logs/kldho-$f.log | awk '{print "KLD", $8, " same top", $15 "%"}'
done
rm -f $K/fq-mixC-ck.gguf
echo "== ck done $(date +%T)"
