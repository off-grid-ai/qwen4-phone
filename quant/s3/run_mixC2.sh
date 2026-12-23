#!/bin/bash
# mixC chain, part 2: GPTQ build in 4 parallel workers (round-robin layers, per-layer blob dumps) -> merge NVQ3 ->
# ho60 (pre) -> codes-frozen distillation at k8 -> NVQ3 + router into the stand-in -> ho60 (post).
# Gate: ho60 clean split (no chunk sharing >= 48 tokens with training text) vs live 90.97% / 0.208, then benchmarks.
set -e
Q=/home/admin1/nord-llm/quant; K=/data/nord/k4; D=/data/nord/quant/s3; PY=/home/admin1/ogad-action/venv/bin/python
cd $Q; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=$K/fq-mixC.gguf; BL=$K/mixC-blobs
mkdir -p $BL
echo "== build start $(date +%T)"
[ $(ls $BL/L*.npz 2>/dev/null | grep -v tmp | wc -l) -eq 40 ] && echo "== blobs exist, skip build" || for w in 0 1 2 3; do
  LS=$(seq -s, $w 4 39)
  $PY s3/mix_build.py $F --plan logs/mixc-plan.json --gptq-cap /data/nord/quant/cap/teacher,/data/nord/quant/cap/trace \
    --layers $LS --blobs $BL --log logs/mix-mixC-w$w.jsonl > logs/mix-mixC-w$w.out 2>&1 &
done
wait
for L in $(seq 0 39); do [ -f $BL/L$(printf %02d $L).npz ] || { echo "missing layer $L"; exit 1; }; done
$PY s3/nvq3_merge.py $BL $K/mixC.nvq3
echo "== built $(date +%T)"
./run_kld_ho.sh $F mixC-pre-k8 16 --override-kv qwen4exp.expert_used_count=int:8
$PY s3/ho60_clean.py logs/kldho-r9v3hi.log logs/kldho-mixC-pre-k8.log
NORD_TOPK=8 $PY s3/train_k4.py $K/mixC.nvq3 $K/k8mixC \
  --template $K/router-k4-template.gguf --trunk /data/nord/dq/fq-GLHi.gguf --overrides /data/nord/router-e256.gguf \
  --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin,$D/kd-trace.bin --steps ${STEPS:-400} \
  --nvq --lr ${LR:-1e-3} --cos --val-every 50 --exclude /data/nord/quant/ho60-q8-logits.bin --log logs/k8mixC.jsonl > logs/k8mixC.out 2>&1
echo "== distilled $(date +%T)"; grep '"val"' logs/k8mixC.jsonl | tail -n 3
$PY s3/nvq3_apply.py $K/k8mixC.nvq3 $F > /dev/null && $PY s3/apply_router.py $K/k8mixC.gguf $F
./run_kld_ho.sh $F mixC-k8 16 --override-kv qwen4exp.expert_used_count=int:8
$PY s3/ho60_clean.py logs/kldho-r9v3hi.log logs/kldho-mixC-k8.log
echo "== mixC done $(date +%T)"
