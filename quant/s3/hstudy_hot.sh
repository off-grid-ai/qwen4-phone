#!/bin/bash
# Equal-or-lower hot-set RAM arms: the top 192 of 256 by traffic (75%) average <= 2.125 bpw; the 64 cold ones go to d4k6.
#  H1 0.1875:d2k5,0.375:d2k4,0.4375:d4k6   hot avg (48*2.625+96*2.125+48*1.625)/192 = 2.125
#  H2 0.125:d2k6,0.625:d4k7,0.25:d4k6      hot avg (32*3.125+160*1.875)/192          = 2.083
#  H3 0.1875:d2k5,0.5625:d4k7,0.25:d4k6    hot avg (48*2.625+144*1.875)/192          = 2.0625
cd /home/admin1/nord-llm/quant
while pgrep -x -f "/bin/bash s3/hstudy_mix.sh" >/dev/null || pgrep -f "hstudy_ctl.sh" >/dev/null; do sleep 20; done
for L in 20 5 35; do for M in "0.1875:d2k5,0.375:d2k4,0.4375:d4k6" "0.125:d2k6,0.625:d4k7,0.25:d4k6" "0.1875:d2k5,0.5625:d4k7,0.25:d4k6"; do
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/admin1/ogad-action/venv/bin/python s3/hstudy.py --dev cuda --threads 4 --layers $L --hb 0 --mix "$M" >> logs/hstudy-mix-hot.out 2>&1
done; done
grep -h '"hb"' logs/hstudy-mix-hot.out | cut -c1-250
