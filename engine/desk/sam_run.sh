#!/bin/bash
# One SAM-runtime measurement: nordchat (CPU AVX2 engine, 16 threads, cores 0-15) on PACK under a cgroup MemoryMax=CAP
# (no swap; page cache counts), experts file dropped from the page cache first. Records memory.peak, SSD bytes read
# (io.stat rbytes), and the sam_step.py replay (seconds per call/step, prefill/decode tok/s).
# usage: sam_run.sh NAME PACKDIR CAP(e.g. 3500M|none) [NJOBS] [extra env K=V ...]
N=$1; PK=$2; CAP=$3; NJ=${4:-2}; shift 4
O=/data/nord/desk/res; D=/data/nord/desk; PORT=8394
/home/admin1/ogad-action/venv/bin/python $D/evict.py /data/nord/pack/hf/*.gguf /data/nord/pack/hf/*.nvq | tail -1 > $O/sam-$N.cache
dd if=/data/nord/pack/hf/trunk-slim.gguf iflag=nocache count=0 2>/dev/null
UNIT=sam-$N-$$; PROPS=(-p MemorySwapMax=0 -p IOAccounting=yes); [ "$CAP" != none ] && PROPS+=(-p MemoryMax=$CAP)
ENVS=(--setenv=NORD_BIN=${NORD_BIN:-$D/nord/nord-avx2} --setenv=NORDCHAT_STATE=$D/nordchat-state-$N); for kv in "$@"; do ENVS+=(--setenv=$kv); done
systemd-run --user --unit=$UNIT -q "${PROPS[@]}" "${ENVS[@]}" taskset -c 0-15 $D/nord/nordchat -m $PK --host 127.0.0.1 --port $PORT -c 16384 -t ${THREADS:-8}
CG=/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value $UNIT)
for i in $(seq 600); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; systemctl --user is-active -q $UNIT || break; sleep 2; done
rb0=$(awk '{for(i=1;i<=NF;i++) if($i~/^rbytes=/){split($i,a,"=");s+=a[2]}} END{print s+0}' $CG/io.stat 2>/dev/null)
/home/admin1/ogad-action/venv/bin/python $D/sam_step.py $PORT $NJ $O/sam-$N.json > $O/sam-$N.txt 2>&1
rb1=$(awk '{for(i=1;i<=NF;i++) if($i~/^rbytes=/){split($i,a,"=");s+=a[2]}} END{print s+0}' $CG/io.stat 2>/dev/null)
echo "mem_peak_GB $(awk '{printf "%.2f", $1/1e9}' $CG/memory.peak) cap $CAP ssd_read_GB_during_replay $(awk -v a=$rb0 -v b=$rb1 'BEGIN{printf "%.1f",(b-a)/1e9}')" >> $O/sam-$N.txt
journalctl --user -u $UNIT --no-pager -q 2>/dev/null | grep -E "pack |hot|experts per layer|error|kill" | tail -4 >> $O/sam-$N.txt
systemctl --user stop $UNIT 2>/dev/null
tail -6 $O/sam-$N.txt
