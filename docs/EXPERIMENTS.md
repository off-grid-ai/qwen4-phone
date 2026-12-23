# Experiments log

Short results of each idea tried after the first release, with the numbers that decided it. Every number is from
held-out text (`calib/heldout/ho60.txt`, vs Q8_0 at 8 experts) or the benchmarks in [BENCHMARKS.md](BENCHMARKS.md).

## Held-out text overlapped calibration text (14 Dec): corrected, clean split from now on

17 of ho60's 76 chunks share runs of 48 to 511 tokens with `calib/mix/codechat.txt`, which the phone build used for
calibration and distillation. The overlap is browser-agent material: the same checker system prompt and the same test-site
page snapshots. On the 59 clean chunks the phone build at 8 experts scores 90.97% same top token and KLD 0.208.
On all 76 chunks it scored 90.46% / 0.196. Every result below that quotes ho60 used all 76 chunks.
From now on builds are compared on the clean split (`quant/s3/ho60_clean.py`), and new distillation runs drop any training
chunk that shares 48 or more tokens with ho60 (`train_k4.py --exclude`). [BENCHMARKS.md](BENCHMARKS.md) has the corrected
table. The benchmark scores were not affected.

| ho60, 8 experts | all 76 chunks | clean 59 chunks |
|---|---|---|
| phone build | 90.46% / 0.196 | 90.97% / 0.208 |
| mixB (below) | 88.81% / 0.248 | 89.82% / 0.259 |

## Repetition-loop counter (14 Dec)

`bench/loops.py` counts an answer as a loop when it hit the length cap and its last 60 characters appear 3 or more
times in its last 1,500 characters. It reproduces the published counts: Q8_0 8 experts 0, phone 8 experts 7,
Q8_0 4 experts 13, phone 4 experts 87 (of 1,462 answers).

## Per-token expert count (14 Dec): no gain

Rule: use the smallest k in 4..8 whose share of the top-8 router weight reaches p. Calibration val split, vs Q8 k8:

| setting | avg experts | KL | same top token |
|---|---|---|---|
| k4 | 4.00 | 0.266 | 85.9% |
| p0.6 | 4.47 | 0.241 | 86.6% |
| k5 | 5.00 | 0.205 | 87.6% |
| p0.7 | 5.28 | 0.196 | 87.7% |
| k6 | 6.00 | 0.174 | 88.7% |
| p0.8 | 6.23 | 0.172 | 89.0% |
| k8 | 8.00 | 0.156 | 89.3% |

Quality follows the average expert count: a fixed k at the same average gives the same KL. Dropped.

## Hadamard rotation before NVQ2 (14 Dec): worse

Block Hadamard on each expert matrix's input dimension, then the production NVQ2 encoder. MoE block output error on 16k
held-out tokens, real routing (lower is better):

| layer | none | block 64 | block 128 | full |
|---|---|---|---|---|
| 5 | 0.1317 | 0.1352 | 0.1356 | 0.1355 |
| 20 | 0.1475 | 0.1551 | 0.1552 | 0.1561 |
| 35 | 0.1680 | 0.1765 | 0.1771 | 0.1771 |

Rotation adds 3-5% error. NVQ2's learned 2-D codebooks with per-64 scales and activation-weighted fitting already
handle outliers; rotation smears the per-channel weighting. Dropped. `quant/s3/hstudy.py`.

## Expert pruning + distillation: 192 of 256 experts (14 Dec): retired

Keep the 192 experts per layer with the most routed weight, then distill routers and NVQ2 scales against Q8 k8 logits
(`quant/s3/train_k4.py`). ho60 at 4 experts:

| build | same top token | KLD | PPL | expert file |
|---|---|---|---|---|
| live 256-expert, k4 | 87.42% | 0.320 | 2.457 | 8.64 GB |
| 192-expert, k4 | 87.95% | 0.269 | 2.310 | 6.48 GB |

128 experts levelled off below the 256-expert build (calibration same-top 84.8% vs 85.9%), dropped. Routers-only
training stalled (85.5-86.1%), dropped.

The benchmarks reverse the ho60 result. At 4 experts on the llama.cpp stand-in:

| build | GSM8K | HumanEval | MBPP | IFEval (strict prompt) | loops (of 1,462) |
|---|---|---|---|---|---|
| live 256-expert, k4 | 80.6 | 76.8 | 70.0 | 50.8 | 87 |
| 192-expert, k4 | 79.4 | 73.2 | 70.0 | 48.4 | 142 |

Loops by task for the 192-expert build: IFEval 118, MBPP 10, GSM8K 12, HumanEval 2. Pruning improves next-token
agreement on held-out text but hurts long generations, so ho60 alone does not judge a pruned build. A k8 re-distill
of the 192-expert set reached calibration KL 0.173 at step 50 against the live k8's 0.156. With the phone now at 8
experts, the 192-expert line is retired at k4 and k8.

## Mixed bit-widths by expert traffic (14 Dec): large gain per layer, whole model loses to the trained live experts

Experts in a layer get very different traffic, so bits go where the tokens go. Each layer's experts are ranked by
routed weight (calibration split) and split into tiers, each with its own VQ format (all with G64 4-bit group scales
and 16 codebooks; bits per weight include the scales and book ids): d2k4 2.125 (= NVQ2), d2k5 2.625, d2k6 3.125,
d4k7 1.875, d4k6 1.625. MoE block output error on 16k held-out tokens, real routing, plain encoder (no GPTQ or KD on
any arm); experts listed busiest first:

| arm | average bits | layer 5 | layer 20 | layer 35 |
|---|---|---|---|---|
| uniform d2k4 | 2.125 | 0.132 | 0.147 | 0.168 |
| 25% d2k5, 50% d2k4, 25% d4k6 | 2.125 | 0.080 | 0.082 | 0.101 |
| 8% d2k6, 25% d2k5, 67% d4k7 | 2.16 | 0.064 | 0.054 | 0.080 |
| 25% d2k4, 75% d4k6 | 1.75 | 0.154 | 0.159 | 0.183 |
| uniform d4k6 | 1.625 | 0.230 | 0.255 | 0.230 |

At equal average bits the error falls by about 40% on every layer. The phone holds the 192 busiest experts in RAM,
which are the ones that get more bits, so a build is sized by its hot set (today 6.476 GB of expert bytes, per-expert
codebooks counted), not by its average. `quant/s3/hstudy.py --mix`, `quant/s3/mix_build.py` (whole-model stand-in,
prints the hot-set budget), `quant/s3/run_mix.sh` (build + judge at 8 experts).

Engine: NVQ3 (`engine/nord/model.c`, `quant/nvq3_pack.py`) stores a format, stride, offset and size per expert, so one
tensor can mix bit-widths. Format code 1 is today's NVQ2 blob. Kernels for the new tiers come once a build wins.

Whole model (mixB): 30 busiest experts per layer d2k6, next 162 d4k7, last 64 d4k6. The hot set is 0.998x today's.
On ho60 at 8 experts per token it scores same-top 88.81%, KLD 0.248 (PPL 2.323), against the phone build's 90.46% / 0.196.
That is 27% more KLD at the same RAM, so the benchmarks were not run.
The layer study compared plain encodes with plain encodes. The live experts carry GPTQ plus KD training, and on the whole
model that training is worth more than the bit split on freshly encoded experts.
Next build (mixC):
- starts from the live trained blobs, re-encoding only the cells where measured sensitivity pays;
- re-encodes those cells with GPTQ (all-token Hessians);
- runs a codes-frozen distillation of scales and routers;
- has to match or beat 90.46% / 0.196 on ho60 before it goes to the benchmarks.

mixC (15 Dec), built from the live trained experts and allocated by measured sensitivity (LookAtMyQuant-style):
1. Calibration on the model's own thinking traces: 790 greedy Q8 generations (GSM8K items removed), with Q8 logits and
   captured MoE inputs.
2. A sensitivity table per layer. Experts are split into 5 traffic buckets (32/32/64/64/64 by rank) and 2 roles
   (gate+up, down). For each cell, 5 formats are tried: d2k6, d2k5, the live trained blob, d4k7 and d4k6. Each is scored by
   MoE output error on trace tokens, weighted up to 5x where the teacher's top-1 and top-2 are close.
3. A per-layer weight from a whole-model KL probe (one layer at d4k6). The first and last layers came out 10 to 20 times
   more sensitive than the middle ones.
4. An exact multiple-choice knapsack over the 160 hot cells at today's hot-set bytes. The flash-only bucket stays on the
   live blobs.
5. A GPTQ re-encode of the chosen cells with Hessians from calibration plus trace tokens. On held-out tokens GPTQ came
   out within ±2% of plain imatrix VQ. With Hessians from calibration text alone it was up to 11% worse: it fits the
   calibration distribution.
6. A codes-frozen distillation at 8 experts of books, row scales, group scales, router and shared gate. ho60-overlapping
   chunks were dropped from the training data.

| ho60, 8 experts | clean 59 chunks | first 10 chunks |
|---|---|---|
| phone build (live) | 90.97% / 0.208 | 88.98% / 0.271 |
| mixC, plan only (untrained re-encodes) | 90.05% / 0.245 | 88.28% / 0.335 |
| mixC after 200 distillation steps | — | 88.08% / 0.308 |

The plan predicted 0.67x the live build's weighted error. The measured result before distillation was 1.18x worse KLD
on the clean split. Distillation cut calibration-validation KL by 29% in 200 steps (0.262 to 0.186). On ho60 it cut KLD
by only 8%, and same-top fell (88.28% to 88.08%) while router drift rose to 0.048. That fit trades top-pick accuracy
for spread, and the benchmarks follow the top pick, so the run was stopped at step 200. Same RAM, more error: mixC does
not ship.

The key lesson is that per-cell sensitivity does not predict whole-model KL here. Likely reasons:
- cell errors in a layer do not add independently;
- the live trained blobs look worse alone than they are in context, because their training tuned them together with
  their neighbours and the router;
- trace-weighted MoE error is not the same as ho60 KLD.

Any later mixed-bit plan has to be checked on the whole model (a short ho60 run per candidate) before it is trusted.
Tools: `quant/s3/mixc_sens.py`, `mixc_probe.py`, `mixc_plan.py`, `mix_build.py --plan --gptq-cap --blobs`,
`nvq3_fmt.py`, `nvq3_merge.py`, `nvq3_apply.py`, `train_k4.py` (NVQ3 input and `--exclude`), `ho60_clean.py`.
