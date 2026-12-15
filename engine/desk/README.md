# SAM desktop runtime: measurement tools (OGAI-E on a laptop-class CPU, whole runtime under 3.5 GB)

Every capped run starts with the model files evicted from the page cache and checked at 0.00 GB (`evict.py`), and runs
inside a cgroup with `MemoryMax=3500000000` and no swap, so the runtime pays for every page it reads.

| Tool | What |
|---|---|
| `prof.sh` | Engine profile on a real SAM prompt (token ids): prefill/decode tok/s and the per-op breakdown (NORD_PROF), under a cap or not |
| `sam_step.py`, `sam_run.sh` | Replay real SAM calls (rl/rounds/q0 tap logs) through nordchat: seconds per call, reused tokens, reply text |
| `exam_run.sh` | One held-out exam job through SAM's harness (rl/q4/exam.sh) against the capped CPU runtime, screenshots included |
| `evict.py` | Evict files from the page cache and report what is still cached (mincore) |
| `mkpacks.py` | Pack copies with a fixed number of hot experts per layer and 8 experts per token |
| `hotcover.py` | Share of SAM's web routing that H hot experts catch (web-ranked vs chat-ranked) and the web rank file |
| `kldab.sh` | A/B quality of two engine builds (ho60 KLD vs Q8) |

Build used: `gcc -O3 -march=haswell -DNORD_MAXT=512 ... lora.c`, run with `-t 8`, `--batch 512`, `NORD_GROUP=8`,
`NORD_SNAPDIR=<dir>`, pack manifest `"batch": 512, "env": {"NORD_TOPK": "8", "NORD_GROUP": "8"}`.
