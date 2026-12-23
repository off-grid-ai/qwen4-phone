#!/bin/bash
# mixC sensitivity over the remaining layers, 4 GPU workers (round-robin layers)
cd /home/admin1/nord-llm/quant
P=/home/admin1/ogad-action/venv/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LS=(${LAYERS:-3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39})
for w in 0 1 2 3; do sel=""; for i in "${!LS[@]}"; do [ $((i%4)) -eq $w ] && sel="$sel,${LS[$i]}"; done
  $P s3/mixc_sens.py --cap /data/nord/quant/cap/trace --logits /data/nord/quant/s3/kd-trace.bin --layers ${sel#,} --out logs/mixc-sens-w$w.jsonl > logs/mixc-sens-w$w.out 2>&1 &
done; wait
