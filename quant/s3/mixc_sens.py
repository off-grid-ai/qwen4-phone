#!/usr/bin/env python3
"""mixC step 2: per-layer sensitivity table for mixed bit-width experts (LookAtMyQuant-style allocation).

Per layer, experts are ranked by the phone's rank file into buckets (default 32,32,64,64,64: the first four are the
192-expert hot set, the last is cold/flash). For every cell (bucket, role, format) - role gu = gate+up, role dn = down -
only that cell is quantized (everything else exact Q8) and we measure the MoE block output error on captured
activations of the model's own traces:
    e = sum_t w_t ||y^_t - y_t||^2 / sum_t w_t ||y_t||^2,   w_t = 1 + A * exp(-(lp1 - lp2))
with lp1/lp2 the teacher's top-1/top-2 log-probs at token t (from the kd logits file), so near-ties - where a small
error flips the greedy pick and starts loops - weigh up to (1+A)x. Positions without teacher logits (first half of
each chunk) get w = 1.
Formats: base = live NVQ2 blobs (--base), dXkY = vq.vq_multi re-encode from Q8 (G64, 4-bit scales, 16 books per cell).
Writes one JSON line per (layer, bucket, role, format) with err and bytes (blob layout as in mix_build.py).
usage: mixc_sens.py --cap /data/nord/quant/cap/trace --logits /data/nord/quant/s3/kd-trace.bin [--layers ..] --out F.jsonl
"""
import sys, json, time, argparse
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant'); sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
import vq
from vq import load_q8, imatrix_weights, SRC, IMAT
from nvq_model import NVQTensor, read_nvq_experts, LogitsFile
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('--cap', required=True); ap.add_argument('--logits', required=True)
ap.add_argument('--base', default='/data/nord/quant/qwen4-experts-nvq2-v3hi.nvq')
ap.add_argument('--rank', default='/data/nord/quant/nvq-rank-chat.bin')
ap.add_argument('--buckets', default='32,32,64,64,64'); ap.add_argument('--fmts', default='d2k6,d2k5,base,d4k7,d4k6')
ap.add_argument('--alpha', type=float, default=4.0); ap.add_argument('--max-tokens', type=int, default=32768)
ap.add_argument('--layers'); ap.add_argument('--out', required=True)
a = ap.parse_args()
dev = 'cuda'
BK = [int(x) for x in a.buckets.split(',')]; assert sum(BK) == 256
FMTS = a.fmts.split(',')
SH = {'gate': (512, 2048), 'up': (512, 2048), 'down': (2048, 512)}


def blob_bytes(f, M, K):
    if f in ('base', 'd2k4'): return 512 + M * (2 + K // 64 + K // 4)
    d, k = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
    return 16 * 2 ** k * d + M * (2 + K // 64 + K * k // d // 8)


# token weights from the teacher's top-1/top-2 margin (capture and logits use the same n_ctx chunking)
lf = LogitsFile(a.logits); nctx = lf.n_ctx
ntok = min(a.max_tokens, lf.n_chunk * nctx)
wt = torch.ones(ntok)
for c in range(ntok // nctx):
    lp = lf.logprobs(c, 'cuda')
    top2 = lp.topk(2, -1).values
    wt[c * nctx + lf.first: c * nctx + lf.first + lf.rows] = (1 + a.alpha * torch.exp(-(top2[:, 0] - top2[:, 1]))).cpu()
    del lp
wt = wt.to(dev)
print(json.dumps(dict(tokens=ntok, w_mean=float(wt.mean()), w_max=float(wt.max()))), flush=True)

rk = np.fromfile(a.rank, np.int32); rank = rk[2:].reshape(rk[0], rk[1])
src = {t.name: t for t in GGUFReader(SRC).tensors}
im = {t.name: t for t in GGUFReader(IMAT).tensors}
bv, bents, _, bne = read_nvq_experts(a.base)
out = open(a.out, 'a')
layers = list(range(40)) if a.layers is None else [int(x) for x in a.layers.split(',')]
for L in layers:
    t0 = time.time()
    x = torch.from_numpy(np.fromfile(f'{a.cap}/L{L:02d}.x16', np.float16, count=ntok * 2048)).view(-1, 2048).to(dev)
    ids = torch.from_numpy(np.fromfile(f'{a.cap}/L{L:02d}.ids', np.int32, count=ntok * 8)).view(-1, 8).long().to(dev)
    gw = torch.from_numpy(np.fromfile(f'{a.cap}/L{L:02d}.w', np.float32, count=ntok * 8)).view(-1, 8).to(dev)
    T = x.shape[0]; w = wt[:T]
    W = {}; IMP = {}; BASE = {}
    for ti, ty in enumerate(('gate', 'up', 'down')):
        name = f'blk.{L}.ffn_{ty}_exps.weight'
        W[ty] = load_q8(src[name]); IMP[ty], _ = imatrix_weights(im, name, 256, W[ty].shape[-1])
        M, K, off, bpe = bents[L * 3 + ti]
        bt = NVQTensor(np.asarray(bv[off: off + bpe * bne]), bne, M, K).cuda()
        with torch.no_grad():
            BASE[ty] = torch.cat([bt.weight(slice(e, e + 32), torch.float32) for e in range(0, bne, 32)])
        del bt
    # per expert: routed tokens, gate weights, exact h and output
    tok, gws, hx, ye = {}, {}, {}, {}
    y = torch.zeros(T, 2048, device=dev)
    for e in range(256):
        m = ids == e; t = m.any(1).nonzero().squeeze(1)
        tok[e] = t; gws[e] = (gw * m).sum(1)[t]
        if t.numel() == 0: continue
        xe = x[t].float()
        hx[e] = F.silu(xe @ W['gate'][e].T) * (xe @ W['up'][e].T)
        ye[e] = hx[e] @ W['down'][e].T
        y.index_add_(0, t, ye[e] * gws[e].unsqueeze(1))
    den = float((w.unsqueeze(1) * y * y).sum())
    order = torch.from_numpy(rank[L].astype(np.int64))
    st = 0
    for b, n in enumerate(BK):
        sel = order[st:st + n].tolist(); st += n
        sel_t = torch.tensor(sel, device=dev)
        for f in FMTS:
            Q = {}
            for ty in ('gate', 'up', 'down'):
                if f == 'base':
                    Q[ty] = BASE[ty][sel_t]
                else:
                    d, k = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
                    Q[ty] = vq.vq_multi(W[ty][sel_t].contiguous(), IMP[ty][sel_t].contiguous(), vq.Cfg(d=d, k1=k, G=64, sbits=4, nc=16, iters=12, rounds=2))
            for role in ('gu', 'dn'):
                dy = torch.zeros(T, 2048, device=dev)
                for j, e in enumerate(sel):
                    t = tok[e]
                    if t.numel() == 0: continue
                    xe = x[t].float()
                    if role == 'gu':
                        yq = (F.silu(xe @ Q['gate'][j].T) * (xe @ Q['up'][j].T)) @ W['down'][e].T
                    else:
                        yq = hx[e] @ Q['down'][j].T
                    dy.index_add_(0, t, (yq - ye[e]) * gws[e].unsqueeze(1))
                err = float((w.unsqueeze(1) * dy * dy).sum()) / den
                nbytes = n * (blob_bytes(f, *SH['gate']) + blob_bytes(f, *SH['up'])) if role == 'gu' else n * blob_bytes(f, *SH['down'])
                rec = dict(layer=L, bucket=b, n=n, role=role, fmt=f, err=err, bytes=nbytes)
                out.write(json.dumps(rec) + '\n'); out.flush()
            del Q
    print(json.dumps(dict(layer=L, tokens=T, sec=round(time.time() - t0, 1))), flush=True)
    del x, ids, gw, W, BASE, hx, ye, y; torch.cuda.empty_cache()
