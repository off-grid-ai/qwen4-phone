#!/bin/bash
# mixC chain, part 3 (after the build): codes-frozen distillation at k8 -> NVQ3 + router into the stand-in -> ho60 (post).
set -e
Q=/home/admin1/nord-llm/quant; K=/data/nord/k4; D=/data/nord/quant/s3; PY=/home/admin1/ogad-action/venv/bin/python
cd $Q; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=$K/fq-mixC.gguf
echo "== distill start $(date +%T)"
NORD_TOPK=8 $PY s3/train_k4.py $K/mixC.nvq3 $K/k8mixC \
  --template $K/router-k4-template.gguf --trunk /data/nord/dq/fq-GLHi.gguf --overrides /data/nord/router-e256.gguf \
  --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin,$D/kd-trace.bin --steps ${STEPS:-400} \
  --nvq --lr ${LR:-1e-3} --cos --val-every 50 --exclude /data/nord/quant/ho60-q8-logits.bin --log logs/k8mixC.jsonl > logs/k8mixC.out 2>&1
echo "== distilled $(date +%T)"; grep '"val"' logs/k8mixC.jsonl | tail -n 3
$PY s3/nvq3_apply.py $K/k8mixC.nvq3 $F > /dev/null && $PY s3/apply_router.py $K/k8mixC.gguf $F
./run_kld_ho.sh $F mixC-k8 16 --override-kv qwen4exp.expert_used_count=int:8
$PY s3/ho60_clean.py logs/kldho-r9v3hi.log logs/kldho-mixC-k8.log
echo "== mixC done $(date +%T)"
