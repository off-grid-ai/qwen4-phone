#!/usr/bin/env python3
"""ho60 clean split: drop every ho60 chunk that shares a run of >= 48 tokens with any text used to train or calibrate
either build (imatrix, GPTQ captures, distillation logits), then score llama-perplexity KLD logs on the kept chunks.

llama-perplexity prints running means per chunk (each ho60 chunk scores the same 255 tokens), so per-chunk values are
n*M_n - (n-1)*M_{n-1}; no new GPU run is needed for a log that already exists.
usage: ho60_clean.py --make                 writes logs/ho60-clean.json (kept chunk ids + why each dropped one was dropped)
       ho60_clean.py LOG [LOG ...]          KLD and same-top on all chunks and on the clean split
"""
import sys, re, json, struct
import numpy as np

HO = '/data/nord/quant/ho60-q8-logits.bin'
OUT = '/home/admin1/nord-llm/quant/logs/ho60-clean.json'
TEXTS = ['/home/admin1/nord-llm/calib/calib.txt', '/home/admin1/nord-llm/calib/mix/codechat.txt',
         '/home/admin1/nord-llm/calib/gen/gencal.txt', '/home/admin1/nord-llm/calib/gen/trace.txt']
KD = ['/data/nord/quant/s3/kd-calib.bin', '/data/nord/quant/s3/kd-codechat.bin', '/data/nord/quant/s3/kd-gencal.bin',
      '/data/nord/quant/s3/kd-trace.bin']
RUN = 48


def toks(p):
    m = np.memmap(p, np.uint8, 'r'); nc, nv, nch = struct.unpack_from('<iii', m, 8)
    return np.frombuffer(m, np.int32, nch * nc, 20).reshape(nch, nc)


def make():
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained('/data/models/Qwen4-35B-A3B/tokenizer-compat')
    srcs = {p: np.array(tk(open(p).read())['input_ids'], np.int32) for p in TEXTS}
    for p in KD: srcs[p] = toks(p).reshape(-1)
    grams = {}
    for p, t in srcs.items():
        for i in range(len(t) - 16): grams.setdefault(t[i:i + 16].tobytes(), p)
    H = toks(HO); keep = []; dropped = {}
    for c, row in enumerate(H):
        cov = np.zeros(len(row), bool); hit = {}
        for j in range(len(row) - 16):
            p = grams.get(row[j:j + 16].tobytes())
            if p: cov[j:j + 16] = True; hit[p] = hit.get(p, 0) + 1
        best = cur = 0
        for v in cov: cur = cur + 1 if v else 0; best = max(best, cur)
        if best >= RUN: dropped[c] = dict(run=best, sources={k.split('/')[-1]: v for k, v in hit.items()})
        else: keep.append(c)
    json.dump(dict(rule=f'drop chunks sharing a run of >= {RUN} tokens with any training/calibration text', n=len(H),
                   keep=keep, dropped=dropped), open(OUT, 'w'), indent=1)
    print(f'ho60: {len(H)} chunks, kept {len(keep)}, dropped {len(dropped)}')
    for c, d in dropped.items(): print(' ', c, d)


def score(log, keep):
    kl, st = [], []
    for l in open(log):
        m = re.match(r'\s*(\d+)\s+[\d.]+ ±\s+[\d.]+\s+[-\d.]+ ±\s+[\d.]+\s+([\d.]+) ±\s+[\d.]+\s+[\d.]+ ±\s+[\d.]+ %\s+([\d.]+) ±', l)
        if m: kl.append(float(m.group(2))); st.append(float(m.group(3)))
    n = np.arange(1, len(kl) + 1)
    ck = np.diff(np.concatenate([[0], np.array(kl) * n])); cs = np.diff(np.concatenate([[0], np.array(st) * n]))
    k = [c for c in keep if c < len(kl)]
    return dict(log=log.split('/')[-1], chunks=len(kl), kld_all=round(float(ck.mean()), 4), top_all=round(float(cs.mean()), 2),
                clean_chunks=len(k), kld_clean=round(float(ck[k].mean()), 4), top_clean=round(float(cs[k].mean()), 2))


if __name__ == '__main__':
    if sys.argv[1] == '--make': make()
    else:
        keep = json.load(open(OUT))['keep']
        for lg in sys.argv[1:]: print(json.dumps(score(lg, keep)))
