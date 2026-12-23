#!/bin/bash
# mixC chain: sensitivity (already running) -> per-layer KL probe (11 layers) -> knapsack plan at today's hot-set bytes ->
# GPTQ build to a real NVQ3 + stand-in -> ho60 (pre) -> codes-frozen distillation at k8 (books, D, s, router, shared gate)
# on calibration + self-trace logits -> NVQ3 + router into the stand-in -> ho60 (post). Gate: ho60 clean split (no chunk sharing >= 48 tokens with training text) vs live 90.97% / 0.2078, then benchmarks.
set -e
Q=/home/admin1/nord-llm/quant; K=/data/nord/k4; D=/data/nord/quant/s3; PY=/home/admin1/ogad-action/venv/bin/python
cd $Q; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=$K/fq-mixC.gguf
while pgrep -f "s3/mixc_sens.py" >/dev/null; do sleep 30; done
cat logs/mixc-sens.jsonl logs/mixc-sens-a.jsonl logs/mixc-sens-b.jsonl logs/mixc-sens-w*.jsonl | $PY -c "
import sys, json, collections
recs=[json.loads(l) for l in sys.stdin]; c=collections.Counter(r['layer'] for r in recs)
full={L for L,n in c.items() if n>=50}; assert full==set(range(40)), sorted(set(range(40))-full)
seen=set(); out=open('logs/mixc-sens-all.jsonl','w')
for r in recs:
    k=(r['layer'],r['bucket'],r['role'],r['fmt'])
    if k not in seen: seen.add(k); out.write(json.dumps(r)+'\n')
print(len(seen),'cells')"
echo "== sens merged $(date +%T)"
[ -f $F ] || { rm -f $K/fq-mixB.gguf; cp /data/nord/quant/fq-r9c.gguf $F; }
$PY s3/mixc_probe.py $F logs/mixc-sens-all.jsonl --logits $D/kd-trace.bin --out logs/mixc-lam.json --chunks 16 \
  --layers 0,4,8,12,16,20,24,28,32,36,39 > logs/mixc-probe.out 2>&1
echo "== probe done $(date +%T)"; cat logs/mixc-lam.json; echo
$PY s3/mixc_plan.py logs/mixc-sens-all.jsonl --lam logs/mixc-lam.json --out logs/mixc-plan.json
$PY s3/flash_bytes.py --plan logs/mixc-plan.json
$PY s3/mix_build.py $F --plan logs/mixc-plan.json --gptq-cap /data/nord/quant/cap/teacher,/data/nord/quant/cap/trace \
  --nvq3 $K/mixC.nvq3 --log logs/mix-mixC.jsonl > logs/mix-mixC.out 2>&1
echo "== built $(date +%T)"; tail -n 2 logs/mix-mixC.out
./run_kld_ho.sh $F mixC-pre-k8 16 --override-kv qwen4exp.expert_used_count=int:8
$PY s3/ho60_clean.py logs/kldho-r9v3hi.log logs/kldho-mixC-pre-k8.log
NORD_TOPK=8 $PY s3/train_k4.py $K/mixC.nvq3 $K/k8mixC \
  --template $K/router-k4-template.gguf --trunk /data/nord/dq/fq-GLHi.gguf --overrides /data/nord/router-e256.gguf \
  --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin,$D/kd-trace.bin --steps ${STEPS:-400} \
  --nvq --lr ${LR:-1e-3} --cos --val-every 50 --exclude /data/nord/quant/ho60-q8-logits.bin --log logs/k8mixC.jsonl > logs/k8mixC.out 2>&1
echo "== distilled $(date +%T)"; grep '"val"' logs/k8mixC.jsonl | tail -n 3
$PY s3/nvq3_apply.py $K/k8mixC.nvq3 $F > /dev/null && $PY s3/apply_router.py $K/k8mixC.gguf $F
./run_kld_ho.sh $F mixC-k8 16 --override-kv qwen4exp.expert_used_count=int:8
$PY s3/ho60_clean.py logs/kldho-r9v3hi.log logs/kldho-mixC-k8.log   # gate: clean split vs the live build (90.97% / 0.2078)
echo "== mixC done $(date +%T)"
