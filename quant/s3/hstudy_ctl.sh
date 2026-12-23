#!/bin/bash
# Control: three traffic-rank subsets all at d2k4 (separate codebooks per subset), isolates the codebook-capacity effect.
# Runs after the hot-set arms (s3/hstudy_hot.sh) so the two never share the GPU.
cd /home/admin1/nord-llm/quant
while pgrep -f "/bin/bash /home/admin1/nord-llm/quant/s3/hstudy_hot.sh" >/dev/null; do sleep 20; done
for L in 20 5 35; do PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python s3/hstudy.py --dev cuda --threads 4 --layers $L --hb 0 --mix "0.25:d2k4,0.5:d2k4,0.25:d2k4" >> logs/hstudy-mix-ctl.out 2>&1; done
grep -h '"hb"' logs/hstudy-mix-*.out | cut -c1-250
