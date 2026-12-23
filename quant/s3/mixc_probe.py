#!/usr/bin/env python3
"""mixC step 2b: whole-model KL per layer, so per-layer MoE errors (mixc_sens.py) become comparable across layers.

On a stand-in that holds the live experts (TARGET, e.g. a copy of fq-r9c.gguf), for each layer L: overwrite layer L's
experts with uniform d4k6 (all 256), run llama-perplexity at 8 experts against the trace teacher logits, then restore
the original bytes. lambda[L] = (KLD_L - KLD_base) / sum over cells of (err_d4k6 - err_base) at layer L.
Writes LAM.json {layer: lambda} and a log line per probe.
usage: mixc_probe.py TARGET.gguf SENS.jsonl --logits kd-trace.bin --out LAM.json [--chunks 16] [--layers ..]
"""
import sys, re, json, time, argparse, subprocess, os
import numpy as np, torch
sys.path.insert(0, '/home/admin1/nord-llm/quant')
import vq
from vq import load_q8, encode_q8, imatrix_weights, SRC, IMAT
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('target'); ap.add_argument('sens'); ap.add_argument('--logits', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--chunks', type=int, default=16); ap.add_argument('--layers')
a = ap.parse_args()
B = '/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973'
R = '/data/home/ogad-action/llama-bin/rt/cudart-llama-b12415-bin-ubuntu-cuda-12.8-x64'
env = dict(os.environ, LD_LIBRARY_PATH=f'{B}:{R}')


def kld():
    cmd = [f'{B}/llama-perplexity', '-m', a.target, '--kl-divergence-base', a.logits, '--kl-divergence', '--chunks', str(a.chunks),
           '-ngl', '99', '-t', '16', '--override-kv', 'qwen4exp.expert_used_count=int:8']
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    m = re.search(r'Mean\s+KLD:\s+([0-9.]+)', p.stdout + p.stderr)
    if not m: raise SystemExit('no KLD in llama-perplexity output:\n' + p.stderr[-2000:])
    return float(m.group(1))


err = {}
for l in open(a.sens):
    r = json.loads(l)
    if r['fmt'] in ('base', 'd4k6'):
        err.setdefault(r['layer'], {}).setdefault(r['fmt'], 0.0); err[r['layer']][r['fmt']] += r['err']
src = {t.name: t for t in GGUFReader(SRC).tensors}
im = {t.name: t for t in GGUFReader(IMAT).tensors}
tgt = {t.name: t for t in GGUFReader(a.target, 'r+').tensors}
k0 = kld(); print(json.dumps(dict(base_kld=k0)), flush=True)
lam = {}
layers = sorted(err) if a.layers is None else [int(x) for x in a.layers.split(',')]
for L in layers:
    t0 = time.time(); saved = {}
    for ty in ('gate', 'up', 'down'):
        name = f'blk.{L}.ffn_{ty}_exps.weight'
        saved[name] = np.array(tgt[name].data, copy=True)
        W = load_q8(src[name]); imp, _ = imatrix_weights(im, name, 256, W.shape[-1])
        tgt[name].data[...] = encode_q8(vq.vq_multi(W, imp, vq.Cfg(d=4, k1=6, G=64, sbits=4, nc=16, iters=12, rounds=2)))
        del W; torch.cuda.empty_cache()
    # writes go through the shared page cache: llama-perplexity's mmap sees them without a flush
    kL = kld()
    for name, b in saved.items(): tgt[name].data[...] = b
    de = err[L]['d4k6'] - err[L]['base']
    lam[L] = (kL - k0) / de if de > 0 else 0.0
    print(json.dumps(dict(layer=L, kld=kL, dkld=kL - k0, derr=de, lam=lam[L], sec=round(time.time() - t0, 1))), flush=True)
    json.dump(lam, open(a.out, 'w'))
