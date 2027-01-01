# 2-bit PLE: parked (15 Dec 2026)

Parked by Mac. It shrinks the download (PLE table 11.0 GB -> 5.4 GB) but barely changes RAM (that memory is clean page cache), so it does not move the SAM north star (web_use under 3.5 GB RAM, fast on consumer hardware). Pick it up again when download size matters.

Where it stopped (benchmarks cut short to free the GPU for SAM training):

| Check | Live build | 2-bit PLE |
|---|---|---|
| GSM8K, 8 experts (500) | 93.0 | 92.6 (463/500) |
| HumanEval, 8 experts (164) | 88.4 | 89.0 (146/164) |
| MBPP, 8 experts | 79.8 | 255 of 257 answered, not scored |
| GSM8K, 4 experts (500) | 80.6 | 83.8 (419/500) |
| Same top word, llama.cpp stand-in, k8 / k4 | 90.39% / 87.18% | 90.19% / 87.09% |

Not done: IFEval and MMLU at k8, the phone speed gate. Results: ~/nord-llm/bench/results/plevq-k8, ple8-k4 on the build box.
