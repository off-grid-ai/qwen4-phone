#!/bin/bash
# One real held-out exam job through SAM's harness (rl/q4/exam.sh) against the desktop SAM runtime: nordchat + OGAI-E on
# the CPU (8 threads), whole runtime incl. the vision helper capped at 3.5 GB (3,500,000,000 bytes, no swap), 16 hot experts
# per layer ranked by SAM's web routing, layer-major prompt reading, per-role prompt cache on the SSD, screenshots at native size.
# usage: exam_run.sh JOB [SB=10]
J=$1; SB=${2:-10}; D=/data/nord/desk; PORT=8395; TAG=desk-$J-$(date +%m%d%H%M)
ST=$D/nordchat-exam; mkdir -p $ST $D/snaps-exam; ln -sf /home/admin1/nord-llm/engine/vision/vocab-qwen4.gguf $ST/vocab-qwen4.gguf
C=$(/home/admin1/ogad-action/venv/bin/python $D/evict.py /data/nord/pack/hf/*.gguf /data/nord/pack/hf/*.nvq /home/admin1/nord-llm/engine/vision/mmproj-qwen4-q8.gguf | tail -1); echo "$C"
case "$C" in *" 0.00 GB"*) ;; *) echo "REFUSING: model files still in the page cache ($C); a capped run would borrow them"; exit 1;; esac
UNIT=desk-exam-$$
systemd-run --user --unit=$UNIT -q -p MemoryMax=3500000000 -p MemorySwapMax=0 \
  --setenv=NORD_BIN=$D/nord/nord-avx2-b512-lora --setenv=NORDCHAT_STATE=$ST --setenv=NORD_SNAPDIR=$D/snaps-exam --setenv=NORD_SERVE_LOG=1 \
  --setenv=NORDVIS_BIN=/home/admin1/nord-llm/engine/vision/nordvis-host --setenv=NORDVIS_MMPROJ=/home/admin1/nord-llm/engine/vision/mmproj-qwen4-q8.gguf \
  --setenv=NORDVIS_THREADS=8 --setenv=NORDVIS_CPUS=0-7 --setenv=NORD_IMG_TOKENS=1600 \
  -p StandardOutput=file:$D/res/exam-$TAG.server.log -p StandardError=file:$D/res/exam-$TAG.server.log \
  taskset -c 0-15 $D/nord/nordchat-lora -m $D/packs/sam16w --host 127.0.0.1 --port $PORT -c 16384 -t 8
CG=/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value $UNIT)
for i in $(seq 300); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 2; done
t0=$(date +%s)
cd /home/admin1/ogad-action && W=/home/admin1/ogad-action Q4=http://127.0.0.1:$PORT TAG=$TAG JOBS=$J SBS=$SB JOB_TIMEOUT=4200 LIMIT_MS=3600000 KEEPALIVE=30 bash rl/q4/exam.sh > $D/res/exam-$TAG.exam.log 2>&1
t1=$(date +%s)
echo "job $J tag $TAG wall $((t1 - t0)) s  mem_peak_GB $(awk '{printf "%.2f", $1/1e9}' $CG/memory.peak) (cap 3.50)" | tee $D/res/exam-$TAG.summary
cat /home/admin1/ogad-action/results/$TAG-scores.txt 2>/dev/null | tee -a $D/res/exam-$TAG.summary
systemctl --user stop $UNIT
