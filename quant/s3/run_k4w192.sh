#!/bin/bash
# k4 candidate W192: C192 + shared expert widened by 512 Q4_0 columns; routers + shared gate + NVQ2 scales/codebooks trained at NORD_TOPK=4 against Q8 top-8 logits (calibration text only).
cd /home/admin1/nord-llm/quant
source ./gpu_wait.sh
D=/data/nord/quant/s3
gpu_wait 25 "k4c train"
NORD_TOPK=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python s3/train_k4.py \
  /data/nord/quant/qwen4-experts-nvq2-v3hi.nvq /home/admin1/nord-k4/k4w192 \
  --template /home/admin1/nord-k4/router-k4-template.gguf --trunk /data/nord/dq/fq-GLHi.gguf --overrides /data/nord/router-e256.gguf \
  --data $D/kd-calib.bin,$D/kd-codechat.bin,$D/kd-gencal.bin --steps ${STEPS:-600} --lr-router ${LRR:-1e-4} --lr-shg ${LRS:-1e-4} \
  --nvq --lr ${LR:-1e-3} --keep-n 192 --full-nvq --shexp-extra ${SHX:-512} --lr-extra ${LRX:-3e-4} --cos --val-every 100 --log logs/k4w192.jsonl
