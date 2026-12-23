#!/usr/bin/env python3
"""Hadamard-rotation study for NVQ2 experts (offline, CPU by default).

Per layer and per block size hb (0 = no rotation, 'full' = whole input dim), quantize gate/up/down with the
production NVQ2 encoder (nvq_core.encode) in the rotated basis W' = W blockdiag(H_hb), un-rotate, and measure
  * relerr   : activation-weighted weight error sum_j E[x_j^2] (W - W^)^2 / sum_j E[x_j^2] W^2 on held-out tokens
  * moe      : MoE-block output relative error ||y^ - y||^2 / ||y||^2 on held-out tokens (true routing, all 3 quantized)
Importance for the encoder = diag of the routed-token covariance in the rotated basis, from the calibration split
(same role as the imatrix in nvq_convert.py), so rotated and unrotated arms are fitted on the same data.
usage: hstudy.py --layers 5,20,35 --hb 0,64,128,full [--dev cpu] [--threads 12]
"""
import sys, json, time, argparse, math
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant'); sys.path.insert(0, '/home/admin1/nord-llm/llama.cpp/gguf-py')
ap = argparse.ArgumentParser()
ap.add_argument('--layers', default='5,20,35'); ap.add_argument('--hb', default='0,64,128,full')
ap.add_argument('--fmt', default='nvq2', help='nvq2 (production encoder) or dXkY e.g. d4k6 (generic vq_multi, G64 s4, 16 books)')
ap.add_argument('--mix', default=None, help='by expert traffic rank, busiest first: "0.25:d2k5,0.5:d2k4,0.25:d4k6"')
ap.add_argument('--dev', default='cpu'); ap.add_argument('--threads', type=int, default=12)
ap.add_argument('--cap', default='/data/nord/quant/cap/teacher'); ap.add_argument('--ntrain', type=int, default=65536)
ap.add_argument('--nval', type=int, default=16384); ap.add_argument('--log', default='/home/admin1/nord-llm/quant/logs/hstudy.jsonl')
a = ap.parse_args()
torch.set_num_threads(a.threads)
import vq
vq.dev = a.dev
import nvq_core
nvq_core.dev = a.dev
from gguf import GGUFReader
dev = a.dev
src = {t.name: t for t in GGUFReader(vq.SRC).tensors}
log = open(a.log, 'a')


def H(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).to(dev)


def rot(X, hb):            # rotate last dim in blocks of hb (H symmetric orthonormal, so it is its own inverse)
    if not hb: return X
    sh = X.shape
    return (X.reshape(-1, hb) @ H(hb)).view(sh)


def routed(ids, w, e):
    m = ids == e; t = m.any(1).nonzero().squeeze(1)
    return t, (w * m).sum(1)[t]


def imp_from(Xin, ids, w, E, hb, per_expert_inputs=None):
    """(E,C) sum over routed tokens of rotated input^2, floored like vq.imatrix_weights."""
    C = Xin.shape[-1] if per_expert_inputs is None else per_expert_inputs[0].shape[-1]
    imp = torch.zeros(E, C, device=dev); cnt = torch.zeros(E, device=dev)
    for e in range(E):
        if per_expert_inputs is None:
            t, _ = routed(ids, w, e); xe = Xin[t].float()
        else:
            xe = per_expert_inputs[e]
        if xe.shape[0]:
            imp[e] = (rot(xe, hb) ** 2).sum(0); cnt[e] = xe.shape[0]
    mean_col = imp.sum(0, keepdim=True) / max(float(cnt.sum()), 1.0)
    return imp + 0.01 * mean_col * (cnt.sum() / E)


def moe(X, ids, w, Wd):
    y = torch.zeros(X.shape[0], 2048, device=dev)
    for e in range(256):
        t, g = routed(ids, w, e)
        if t.numel() == 0: continue
        xe = X[t].float()
        h = F.silu(xe @ Wd['gate'][e].T) * (xe @ Wd['up'][e].T)
        y.index_add_(0, t, (h @ Wd['down'][e].T) * g.unsqueeze(1))
    return y


def wrel(W, Wh, imp):
    return float((imp.unsqueeze(1) * (W - Wh) ** 2).sum() / (imp.unsqueeze(1) * W * W).sum())


for L in [int(x) for x in a.layers.split(',')]:
    t0 = time.time()
    d = a.cap
    x = torch.from_numpy(np.fromfile(f'{d}/L{L:02d}.x16', np.float16)).view(-1, 2048)
    ids = torch.from_numpy(np.fromfile(f'{d}/L{L:02d}.ids', np.int32)).view(-1, 8).long()
    w = torch.from_numpy(np.fromfile(f'{d}/L{L:02d}.w', np.float32)).view(-1, 8)
    Xv, iv, wv = x[-a.nval:].to(dev), ids[-a.nval:].to(dev), w[-a.nval:].to(dev)
    Xt, it, wt = x[:-a.nval][:a.ntrain].to(dev), ids[:-a.nval][:a.ntrain].to(dev), w[:-a.nval][:a.ntrain].to(dev)
    Wf = {ty: vq.load_q8(src[f'blk.{L}.ffn_{ty}_exps.weight']).float() for ty in ('gate', 'up', 'down')}
    # down inputs (exact gate/up), per expert, train + val
    def hin(X, ids_, w_):
        out = []
        for e in range(256):
            t, _ = routed(ids_, w_, e); xe = X[t].float()
            out.append(F.silu(xe @ Wf['gate'][e].T) * (xe @ Wf['up'][e].T))
        return out
    Ht, Hv = hin(Xt, it, wt), hin(Xv, iv, wv)
    imp_val = {'gate': imp_from(Xv, iv, wv, 256, 0), 'down': imp_from(None, None, None, 256, 0, Hv)}
    imp_val['up'] = imp_val['gate']
    yref = moe(Xv, iv, wv, Wf)
    mass = torch.zeros(256, device=dev).index_add_(0, it.flatten(), wt.flatten().float())
    order = torch.argsort(mass, descending=True)
    print(json.dumps(dict(layer=L, prep_sec=round(time.time() - t0, 1), ntrain=int(Xt.shape[0]))), flush=True)
    for hbs in a.hb.split(','):
        t1 = time.time(); Wq = {}; rec = dict(layer=L, hb=hbs, fmt=a.mix or a.fmt)
        for ty in ('gate', 'up', 'down'):
            C = Wf[ty].shape[-1]
            hb = 0 if hbs == '0' else (C if hbs == 'full' else min(int(hbs), C))
            imp = imp_from(Xt, it, wt, 256, hb) if ty != 'down' else imp_from(None, None, None, 256, hb, Ht)
            Wr = rot(Wf[ty], hb)
            if a.mix:
                Whr = torch.empty_like(Wr); st = 0
                parts = a.mix.split(',')
                for pi, part in enumerate(parts):
                    fr, f = part.split(':'); n = round(float(fr) * 256) if pi < len(parts) - 1 else 256 - st
                    sel = order[st:st + n]; st += n
                    dd, kk = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
                    Whr[sel] = vq.vq_multi(Wr[sel].contiguous(), imp[sel].contiguous(), vq.Cfg(d=dd, k1=kk, G=64, sbits=4, nc=16, iters=12, rounds=2))
            elif a.fmt == 'nvq2':
                Whr, _ = nvq_core.encode(Wr, imp)
            else:
                dd, kk = int(a.fmt[1:a.fmt.index('k')]), int(a.fmt[a.fmt.index('k') + 1:])
                Whr = vq.vq_multi(Wr, imp, vq.Cfg(d=dd, k1=kk, G=64, sbits=4, nc=16, iters=12, rounds=2))
            Wq[ty] = rot(Whr, hb)
            rec[f'{ty}_relerr'] = wrel(Wf[ty], Wq[ty], imp_val[ty])
        y = moe(Xv, iv, wv, Wq)
        rec['moe_relerr'] = float(((y - yref) ** 2).sum() / (yref ** 2).sum())
        rec['sec'] = round(time.time() - t1, 1)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
