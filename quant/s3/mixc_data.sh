#!/bin/bash
# mixC step 1: teacher logits + MoE activation capture on the model's own traces (calib/gen/trace.txt), Q8_0 at 8 experts,
# n_ctx 512, 64 chunks (same chunking for both, so token t of the capture lines up with the logits file).
set -e
B=/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973
R=/data/home/ogad-action/llama-bin/rt/cudart-llama-b12415-bin-ubuntu-cuda-12.8-x64
Q8=/data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf
T=/home/admin1/nord-llm/calib/gen/trace.txt
cd /home/admin1/nord-llm/quant
echo "== logits $(date +%T)"
LD_LIBRARY_PATH=$B:$R $B/llama-perplexity -m $Q8 -f $T --kl-divergence-base /data/nord/quant/s3/kd-trace.bin \
  -c 512 -b 2048 --chunks 64 -ngl 99 -t 16 > logs/kd-trace.log 2>&1
echo "== capture $(date +%T)"
mkdir -p /data/nord/quant/cap/trace
LD_LIBRARY_PATH=$B:$R capture/capture_cuda $Q8 $T /data/nord/quant/cap/trace 512 64 16 > /data/nord/quant/cap/trace.log 2>&1
ls -la /data/nord/quant/s3/kd-trace.bin; du -sh /data/nord/quant/cap/trace
echo "== done $(date +%T)"
