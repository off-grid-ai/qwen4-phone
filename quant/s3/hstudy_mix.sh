#!/bin/bash
# Traffic-ranked mixed bit-widths vs uniform, layer 20 then 5/35 (bpw incl. 4-bit scale + 4-bit book id per 64):
#  d2k4 2.125 | d2k5 2.625 | d2k6 3.125 | d4k6 1.625 | d4k7 1.875
cd /home/admin1/nord-llm/quant
PY=/home/admin1/ogad-action/venv/bin/python; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for L in 20 5 35; do
  $PY s3/hstudy.py --dev cuda --threads 4 --layers $L --hb 0 --fmt d2k4 > logs/hstudy-mix-L$L-u.out 2>&1
  for M in "0.25:d2k5,0.5:d2k4,0.25:d4k6" "0.08:d2k6,0.25:d2k5,0.67:d4k7" "0.25:d2k4,0.75:d4k6" "1.0:d4k6"; do
    $PY s3/hstudy.py --dev cuda --threads 4 --layers $L --hb 0 --mix "$M" >> logs/hstudy-mix-L$L.out 2>&1
  done
done
grep -h '"hb"' logs/hstudy-mix-*.out | cut -c1-280
