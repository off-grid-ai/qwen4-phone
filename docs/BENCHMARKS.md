# Benchmarks: is the 2-bit phone build lobotomized?

Short answer: **the 2-bit weights are not. Running only 4 experts per token is what costs quality.** At the model's normal
8 experts, the phone's 2-bit weights match the full Q8_0 model on MMLU and score within 3–6 points on maths, code and
instruction following. The phone runs 8 experts per token by default (since 14 Dec 2026). The 4-expert fast mode (`NORD_TOPK=4`) costs 8–29
points. The full Q8_0 model loses almost as much at 4 experts (4–24 points). So most of the drop comes from the expert count,
not the 2-bit squeeze.

## Results

Score, then the change vs the full model at 8 experts in brackets, with a paired 95% interval (same questions for every model).
Bold marks the reference column.

<!-- table:start -->
| Benchmark | n | Full Q8_0, 8 experts (reference) | Phone build, 4 experts (fast mode) | Phone build, 8 experts | Full Q8_0, 4 experts (control) | Desktop IQ3_XXS-Q8, 8 experts | Desktop IQ2_S-Q8, 8 experts |
|---|---|---|---|---|---|---|---|
| GSM8K (maths, exact match) | 500 | **97.2** | 80.6 (-16.6 ± 3.5) | 93.0 (-4.2 ± 2.2) | 83.2 (-14.0 ± 3.2) | 96.2 (-1.0 ± 1.6) | 95.8 (-1.4 ± 1.3) |
| MMLU (knowledge, 0-shot CoT) | 1000 | **86.1** | 77.9 (-8.2 ± 2.6) | 85.7 (-0.4 ± 2.0) | 82.5 (-3.6 ± 2.2) | 86.6 (+0.5 ± 1.9) | 86.5 (+0.4 ± 1.9) |
| HumanEval (code, pass@1) | 164 | **92.7** | 76.8 (-15.9 ± 6.6) | 88.4 (-4.3 ± 4.3) | 81.7 (-11.0 ± 5.9) | 90.9 (-1.8 ± 3.2) | 90.2 (-2.4 ± 3.8) |
| MBPP sanitized (code, pass@1) | 257 | **86.0** | 70.0 (-16.0 ± 5.2) | 79.8 (-6.2 ± 4.0) | 74.7 (-11.3 ± 4.4) | 85.2 (-0.8 ± 3.1) | 87.5 (+1.6 ± 3.7) |
| IFEval (instructions, prompt-level strict) | 541 | **80.0** | 50.8 (-29.2 ± 4.7) | 76.7 (-3.3 ± 3.6) | 55.6 (-24.4 ± 4.4) | 78.2 (-1.8 ± 3.2) | 75.4 (-4.6 ± 3.6) |

- GSM8K: 500 of 1,319 test, shuffled seed 1234
- MMLU: 1,000 of 14,042 test, stratified by subject, seed 1234
- HumanEval: all 164
- MBPP sanitized: all 257 test
- IFEval: all 541
<!-- table:end -->

Columns:
- **Full Q8_0, 8 experts**: `Qwen4-35B-A3B-Q8_0.gguf` as shipped. This is the reference.
- **Phone build, 4 experts (fast mode)**: the exact weights the Nord runs: v3hi NVQ2 2-bit experts, the 256-expert router, the
  IQ4_NL hc and qkv_gate dense layers (`router-e256`, `d4-hc`, `d-qkv-iq4`), with 4 routed experts per token as on the phone.
- **Phone build, 8 experts**: same weights at the model's default 8 experts.
- **Full Q8_0, 4 experts (control)**: the full model with the same 4-expert setting. This separates "fewer experts" from "2-bit".
- **Desktop IQ3_XXS-Q8 / IQ2_S-Q8**: stock llama.cpp quants (experts IQ3_XXS or IQ2_S, everything else Q8_0) at 8 experts.

## Held-out next-token agreement (already measured)

Same models on `calib/heldout/ho60.txt` (76 chunks × 512 tokens), vs Q8_0 logits at 8 experts.

**Correction (14 Dec).** We first described ho60 as text not used for tuning. That was not fully true. 17 of its 76 chunks
share a run of 48 or more tokens with `calib/mix/codechat.txt`, which the phone build used for calibration and distillation.
The overlap is browser-agent material: the same checker system prompt and the same test-site page snapshots.
The "clean" columns drop those 17 chunks and score the other 59 from the same logs, so no number was re-run.
- Tool: `quant/s3/ho60_clean.py`.
- Chunk list and reasons: `quant/logs/ho60-clean.json`.

The benchmark scores above are not affected. Those questions were never in any training text.
From here on, held-out comparisons use the clean split.

| Model | Same top token (all 76 / clean 59) | Mean KLD (all / clean) | Perplexity (all) | Log |
|---|---|---|---|---|
| Full Q8_0, 8 experts | 100% (reference) | 0 | 2.165 | — |
| Phone build, 4 experts (fast mode) | 87.42% / 88.38% | 0.320 / 0.325 | 2.457 | `quant/logs/kldho-r9-top4.log` |
| Phone build, 8 experts | 90.46% / 90.97% | 0.196 / 0.208 | 2.177 | `quant/logs/kldho-r9v3hi.log` |
| Full Q8_0, 4 experts | 86.71% / 88.14% | 0.302 / 0.291 | 2.574 | `quant/logs/kldho-q8-top4.log` |
| Desktop IQ3_XXS-Q8, 8 experts | 92.97% / 93.21% | 0.110 / 0.118 | 2.216 | `quant/logs/kldho-gguf-IQ3_XXS-Q8.log` |
| Desktop IQ2_S-Q8, 8 experts | 90.70% / 91.17% | 0.178 / 0.193 | 2.304 | `quant/logs/kldho-gguf-IQ2_S-Q8.log` |

On the clean split, KLD rises for the phone build and the desktop quants alike, and the ranking stays the same.
The one claim that weakens is about the 4-expert fast mode. On all chunks the phone build led Q8_0 at 4 experts by
0.7 points of same-top. On the clean split the lead is 0.2 points, and its KLD is higher (0.325 vs 0.291).

## What it shows

At 8 experts the 2-bit phone weights stay close to the full model on every benchmark: MMLU 85.7 vs 86.1, GSM8K 93.0 vs
97.2, HumanEval 88.4 vs 92.7, MBPP 79.8 vs 86.0, IFEval 76.7 vs 80.0. Held-out perplexity is 2.177 vs 2.165, so that build
is not lobotomized. The 4-expert fast mode is a different matter. It loses 8 points on MMLU, 16 on
GSM8K, HumanEval and MBPP, and 29 on IFEval, mostly through arithmetic slips ("12 × 35 = 440") and, on IFEval, repetition
loops under greedy decoding (98 of 541 answers hit the length cap, vs 21 for the full model). The full Q8_0 model at 4
experts shows the same pattern (−3.6, −14, −11, −11, −24), so most of that cost belongs to the 4-expert speed setting, not
to the 2-bit compression. The phone build's own share is the gap between those two columns: 2–5 points (MMLU 4.6). On
held-out text the phone build at 4 experts is level with Q8_0 at 4 experts (88.4% vs 88.1% same top token on the clean
split). The 87.4% vs 86.7% lead first reported here was partly from chunks that overlap the phone build's calibration text.

For scale: the stock llama.cpp desktop quants with 2–3-bit experts and Q8_0 everything else (IQ2_S-Q8, IQ3_XXS-Q8, 25–27 GB)
are within 1–5 points of full Q8_0 at 8 experts. The phone build at 8 experts trails them by 2–8 points on GSM8K and code.
That gap is the likely price of fitting a phone: smaller experts (NVQ2 is about 2 bits per weight vs about 2.5 for IQ2_S) and 4-bit dense layers (IQ4_NL hc and qkv_gate) where the desktop files keep Q8_0. If the phone offered 8
experts as an option, it would trade speed for close-to-full quality.

## Repetition loops

Every answer in IFEval, GSM8K, HumanEval and MBPP (1,462 per model, greedy) checked for a repetition loop: the same
text repeating at the end of an answer that ran into the length cap.

| Model | Hit the length cap | Repetition loops |
|---|---|---|
| Full Q8_0, 8 experts | 27 | 0 |
| Phone build, 8 experts | 25 | 7 |
| Full Q8_0, 4 experts | 108 | 13 |
| Phone build, 4 experts | 208 | 87 |

## Speed on the phone by expert count

OnePlus Nord (2020, Snapdragon 765G, 12 GB), the live chat server, two code prompts, two runs each, 200-token answers:

| Experts per token | Code tok/s |
|---|---|
| 4 | 10.7–11.3 |
| 6 | 9.3–9.7 |
| 8 | 7.7–8.8 |

Going from 4 to 8 experts costs about 22% of the speed. Set it with `NORD_TOPK` in `engine.args` on the phone.

## Memory on the phone by experts held in RAM

The engine keeps the `--nvq-hot` busiest experts of each layer in RAM (ranked by `nvq-rank-chat.bin`). Every other
expert is read from flash when a token routes to it. Fewer hot experts means less memory and more flash reads per token.
The answers do not change: the hot set is only a cache.

OnePlus Nord (2020, Snapdragon 765G, 12 GB, UFS 2.1, LineageOS), 8 experts per token, cooler on. The phone build is
unchanged; only `--nvq-hot` changes:

| Experts in RAM per layer | Expert bytes in RAM | Flash reads per token | Engine memory | Engine RSS | 1 GB huge pages in use | Code tok/s (2 runs) | Same answers as 192 |
|---|---|---|---|---|---|---|---|
| 192 (default) | 6.48 GB | 19 MB | 9.2 GB | 1.25 GB | 8 | 7.05 / 6.99 | reference |
| 64 | 2.16 GB | 129 MB | 5.2 GB | 1.17 GB | 4 | 3.81 / 3.88 | 5 of 5 |
| 32 | 1.08 GB | 186 MB | 4.2 GB | 1.16 GB | 3 | 2.96 / 2.92 | 5 of 5 |
| 16 | 0.54 GB | 223 MB | 3.2 GB | 1.18 GB | 2 | 2.57 / 2.55 | 5 of 5 |

- **Expert bytes in RAM:** hot experts × 40 layers × 0.843 MB (gate, up and down NVQ2 blobs).
- **Flash reads per token:** an upper bound. Every pick of an expert outside the hot set counts as a full read
  (8 picks × 40 layers, traffic from 65k calibration tokens). The page cache saves part of it.
- **Engine memory:** engine RSS plus the 1 GB huge pages it uses for the hot experts. The phone reserves the huge-page
  pool at boot, so that part never shows up in the phone's available memory. The drop in `MemAvailable` was 604 to
  684 MB at every hot count, which counts only the non-huge-page part.
- **Code tok/s:** one code prompt (a palindrome function), 300 tokens, temperature 0, run twice. This is not the prompt
  set of the speed table above.
- **Same answers:** 5 prompts at temperature 0, 120 tokens each, compared word for word with the 192 run.

The answers matched at every hot count: holding fewer experts in RAM saves memory without changing what the model says.
It costs speed on this phone's UFS 2.1 flash: 7.0 tok/s at 192 falls to 2.6 tok/s at 16. Engine memory falls from
9.2 GB to 3.2 GB. The phone's default stays at 192; low-RAM mode is opt-in with `--nvq-hot`.

Those rows round the hot set up to whole 1 GB pages. Since PR #18 the engine takes only whole pages and puts the rest
in normal memory. Same phone, same answers (5 of 5 vs the old 192):

| Experts in RAM per layer | Engine memory | Engine RSS | 1 GB huge pages in use | Code tok/s (2 runs) |
|---|---|---|---|---|
| 192 (default) | **8.2 GB** (was 9.2) | 1.24 GB | 7 | 8.09 / 7.74 |
| 16 | **2.3 GB** (was 3.2) | 1.34 GB | 1 | 1.96 / 2.02 |

## How it was run

- Harness: `bench/run.py` (written for this, no external eval framework), driving `llama-server` b12973 over its OpenAI
  chat endpoint. Raw per-question prompts, outputs and verdicts are in `bench/results/<model>/<task>.jsonl`.
- Same chat template (the model's own, `--jinja`), thinking off (`enable_thinking: false`), greedy (temperature 0, top-k 1),
  seed 1234, 8 parallel slots, all layers on the GPU (NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, CUDA). Same prompts and same question subset for every model.
- GSM8K: 500 test questions (shuffled, seed 1234), step-by-step, final line "The answer is N", exact match on the number.
- MMLU: 1,000 test questions stratified by subject (seed 1234), zero-shot chain of thought, final line "Answer: X"
  (simple-evals style), letter accuracy.
- HumanEval: all 164, pass@1, prompt + completion + official tests. MBPP: sanitized test split, all 257, pass@1 against
  the listed asserts. Code runs in a bubblewrap sandbox (no network, read-only system, 15 s, 2 GB).
- IFEval: all 541 prompts, scored with the standard instruction checks (lm-evaluation-harness `ifeval` code, seeded);
  the table shows prompt-level strict accuracy. Loose and instruction-level scores are in `bench/results/<model>/ifeval_score.json`.
- Subsets: `bench/data/*.jsonl`, built by `bench/prep.py` from the public Hugging Face datasets.

## Caveats

- The phone build is scored through a llama.cpp stand-in (`fq-r9c.gguf`): the phone's exact expert and
  dense values written into Q8_0/F32 slots. Weights match the phone; the arithmetic is llama.cpp CUDA, not the phone's C engine.
  The same stand-in on CPU gives 85.7% same-top at 4 experts vs 87.4% on GPU, so the backend alone moves results a little.
- The phone's MTP drafting and flash-backed experts don't change outputs (exact speculative decoding), so they aren't modelled.
- Greedy decoding with batched slots is not bit-exact between runs. Single questions can flip; the totals are stable to about ±1 point.
- n is a few hundred per set, so differences under about 3 points are within noise (see the ± intervals).
