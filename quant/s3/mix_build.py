#!/usr/bin/env python3
"""Mixed bit-width experts by router-traffic rank -> llama.cpp stand-in (exact reconstruction in Q8_0 slots).

Per layer, experts are ranked by the phone's rank file (nvq-rank-chat.bin: int L, int E, then per layer E ids hottest first).
--mix "32:d2k6,160:d4k7,64:d4k6" gives the hottest 32 d2k6, the next 160 d4k7, the last 64 d4k6 (counts sum to 256).
A tier named "base" keeps the live NVQ2 blobs (--base, e.g. v3hi: GPTQ + KD) unchanged; any dXkY tier is re-encoded from
the Q8_0 source with vq.vq_multi (G64, 4-bit scales, 16 codebooks of 2^Y entries per tier and tensor), imatrix-weighted.
Prints bytes per tier and the RAM of the hot set (--hot, default 192) under a per-expert-blob layout:
  dXkY expert blob = 16 books x 2^Y x X int8 + M rows x (2 B fp16 D + K/64 meta + K*Y/X/8 code bytes)
usage: mix_build.py TARGET.gguf --mix SPEC [--base v3hi.nvq] [--layers 0,1,..] [--hot 192]
  (TARGET: a byte copy of the live stand-in, e.g. cp /data/nord/quant/fq-r9c.gguf TARGET first; only expert tensors change)
"""
import sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, '/home/admin1/nord-llm/quant'); sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
import vq
import torch.nn.functional as F
import vq_gptq, nvq3_fmt
from vq import load_q8, encode_q8, imatrix_weights, SRC, IMAT
from nvq_model import NVQTensor, read_nvq_experts
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('target'); ap.add_argument('--mix', default=None)
ap.add_argument('--plan', default=None, help='mixc_plan.py output: per layer, bucket and role (gu/dn) format; overrides --mix')
ap.add_argument('--buckets', default='32,32,64,64,64', help='with --plan: bucket sizes by rank')
ap.add_argument('--base', default='/data/nord/quant/qwen4-experts-nvq2-v3hi.nvq')
ap.add_argument('--rank', default='/data/nord/quant/nvq-rank-chat.bin')
ap.add_argument('--layers'); ap.add_argument('--hot', type=int, default=192); ap.add_argument('--log')
ap.add_argument('--dry', action='store_true', help='only print the byte budget')
ap.add_argument('--gptq-cap', default=None, help='capture dirs (comma list): encode dXkY tiers with GPTQ (s3/vq_gptq.py) instead of plain imatrix VQ')
ap.add_argument('--nvq3', default=None, help='also write the packed experts as an NVQ3 file (base tiers = v3hi bytes)')
ap.add_argument('--blobs', default=None, help='dir: save each layer\'s packed experts as L##.npz (merge with nvq3_merge.py); for parallel builds')
ap.add_argument('--all-tokens', type=int, default=8192, help='tokens for the all-token Hessian of rarely routed experts')
a = ap.parse_args()

PLAN = json.load(open(a.plan))['plan'] if a.plan else None
BK = [int(x) for x in a.buckets.split(',')]
if PLAN is None:
    tiers = []
    for part in a.mix.split(','):
        n, f = part.split(':'); tiers.append((int(n), f))
    assert sum(n for n, _ in tiers) == 256, 'tier counts must sum to 256'
else:
    tiers = [(n, 'base') for n in BK]   # byte budget below is printed per layer plan instead
    a.mix = 'plan:' + a.plan


def layer_tiers(L, ty):
    if PLAN is None: return tiers
    role = 'dn' if ty == 'down' else 'gu'
    return [(n, PLAN[str(L)][str(b)][role]) for b, n in enumerate(BK)]


def blob_bytes(f, M, K):
    if f in ('base', 'd2k4'): return 512 + M * (2 + K // 64 + K // 4)
    d, k = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
    return 16 * 2 ** k * d + M * (2 + K // 64 + K * k // d // 8)


SH = {'gate': (512, 2048), 'up': (512, 2048), 'down': (2048, 512)}
per_tier = []; hot_b = 0; all_b = 0; seen = 0
for n, f in tiers:
    b = sum(blob_bytes(f, *SH[t]) for t in SH) * n * 40
    per_tier.append((f, n, b / 1e9)); all_b += b
    hot_n = max(0, min(n, a.hot - seen)); hot_b += sum(blob_bytes(f, *SH[t]) for t in SH) * hot_n * 40; seen += n
base_hot = sum(blob_bytes('base', *SH[t]) for t in SH) * a.hot * 40
budget = dict(mix=a.mix, tiers=[dict(fmt=f, n=n, GB=round(g, 3)) for f, n, g in per_tier], all_GB=round(all_b / 1e9, 3),
              hot=a.hot, hot_GB=round(hot_b / 1e9, 3), live_hot_GB=round(base_hot / 1e9, 3), hot_vs_live=round(hot_b / base_hot, 4))
print(json.dumps(budget), flush=True)
if a.dry: sys.exit(0)

rk = np.fromfile(a.rank, np.int32); RL, RE = rk[0], rk[1]; rank = rk[2:].reshape(RL, RE)
src = {t.name: t for t in GGUFReader(SRC).tensors}
im = {t.name: t for t in GGUFReader(IMAT).tensors}
tgt = {t.name: t for t in GGUFReader(a.target, 'r+').tensors}
bv, bents, bnl, bne = read_nvq_experts(a.base)
layers = list(range(40)) if a.layers is None else [int(x) for x in a.layers.split(',')]
NW = nvq3_fmt.NVQ3Writer(a.nvq3) if a.nvq3 else None
if NW: assert a.layers is None, '--nvq3 needs all 40 layers'
log = open(a.log, 'a') if a.log else None
t0 = time.time()
for L in layers:
    order = torch.from_numpy(rank[L].astype(np.int64)).cuda()
    if a.gptq_cap:
        X, IDS, GW = vq_gptq.load_caps(a.gptq_cap, L)
        XA = X[torch.randperm(X.shape[0], device=X.device)[:a.all_tokens]].float()
    WQ = {}; LB = {}
    for ti, ty in enumerate(('gate', 'up', 'down')):
        name = f'blk.{L}.ffn_{ty}_exps.weight'
        W = load_q8(src[name]); E, R, C = W.shape
        imp, _ = imatrix_weights(im, name, E, C)
        M, K, off, bpe = bents[L * 3 + ti]
        bt = NVQTensor(np.asarray(bv[off: off + bpe * bne]), bne, M, K).cuda()
        with torch.no_grad():
            Wb = torch.cat([bt.weight(slice(e, e + 32), torch.float32) for e in range(0, bne, 32)])
        Wh = torch.empty_like(W); st = 0; rec = dict(layer=L, type=ty)
        for n, f in layer_tiers(L, ty):
            sel = order[st:st + n]; st += n
            if f == 'base':
                Wh[sel] = Wb[sel]
                if NW:
                    for e in sel.tolist(): NW.put(L, ti, e, 1, bv[off + e * bpe: off + (e + 1) * bpe])
                for e in sel.tolist(): LB[(ti, e)] = (1, np.asarray(bv[off + e * bpe: off + (e + 1) * bpe]))
            else:
                d, k = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
                if a.gptq_cap:
                    sl = sel.tolist()

                    def Xin(j, ty=ty, sl=sl):
                        e = sl[j]; m = IDS == e; t = m.any(1).nonzero().squeeze(1); g = (GW * m).sum(1)[t]
                        xr = X[t].float()
                        if ty != 'down': return xr, g, XA
                        act = lambda z: F.silu(z @ WQ['gate'][e].T) * (z @ WQ['up'][e].T)
                        return act(xr), g, act(XA)
                else:
                    Xin = None
                bl, Wd = vq_gptq.encode_tier(W[sel].contiguous(), imp[sel].contiguous(), d, k, Xin)
                Wh[sel] = Wd
                if NW:
                    blc = bl.cpu().numpy()
                    for j, e in enumerate(sel.tolist()): NW.put(L, ti, e, nvq3_fmt.fmt_code(f), blc[j])
                blc = bl.cpu().numpy()
                for j, e in enumerate(sel.tolist()): LB[(ti, e)] = (nvq3_fmt.fmt_code(f), blc[j])
                del bl, Wd
            num = float((imp[sel].unsqueeze(1) * (W[sel] - Wh[sel]) ** 2).sum()); den = float((imp[sel].unsqueeze(1) * W[sel] ** 2).sum())
            rec[f'{f}@{st - n}'] = round(num / den, 5)
        tgt[name].data[...] = encode_q8(Wh)
        if ty != 'down': WQ[ty] = Wh
        rec['sec'] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        if log: log.write(json.dumps(rec) + '\n'); log.flush()
        del W, Wb, bt; torch.cuda.empty_cache()
    del WQ
    if a.blobs:
        import os
        os.makedirs(a.blobs, exist_ok=True)
        keys = sorted(LB)
        np.savez(f'{a.blobs}/L{L:02d}.tmp.npz', ti=np.array([k[0] for k in keys]), e=np.array([k[1] for k in keys]),
                 code=np.array([LB[k][0] for k in keys]), size=np.array([LB[k][1].size for k in keys]),
                 data=np.concatenate([LB[k][1] for k in keys]))
        os.replace(f'{a.blobs}/L{L:02d}.tmp.npz', f'{a.blobs}/L{L:02d}.npz')
    del LB
    if a.gptq_cap: del X, IDS, GW, XA
if NW: print(json.dumps(dict(nvq3=a.nvq3, GB=round(NW.close() / 1e9, 3))), flush=True)
print(json.dumps(dict(done=True, minutes=round((time.time() - t0) / 60, 1))))
