#!/bin/bash
# After the NVQ2 rotation sweep, run lower-bit VQ arms (d4k6, d2k3 at ~1.6 bpw) on layer 20 with and without H128.
cd /home/admin1/nord-llm/quant
while pgrep -f "s3/hstudy.py" >/dev/null; do sleep 15; done
for f in d4k6 d2k3; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python s3/hstudy.py --dev cuda --threads 4 \
    --layers 20 --hb 0,128 --fmt $f > logs/hstudy-L20-$f.out 2>&1
done
grep -h '"hb"' logs/hstudy-L5-35.out logs/hstudy-L20-d*.out | cut -c1-260
