#!/usr/bin/env python3
"""Prototype vector-quantization formats for Qwen4-35B-A3B routed experts (GPU, torch).

Format family ("NVQ"):
  * weights split into rows along the INPUT dim (2048 for gate/up, 512 for down)
  * optional block Hadamard rotation along the input dim (activation side rotation is ~free:
    x is shared by every expert of a layer for gate/up; down input is 512-d per expert)
  * per (row, group of G weights) scale: `sbits`-bit linear code x per-row fp16 max
  * each group of d consecutive (scaled) weights -> index into a learned codebook (per tensor = per layer x {gate,up,down})
    stage 1: 2^k1 entries, optional stage 2 (residual) 2^k2 entries
  * objective = imatrix-weighted output error: sum_e,r,j in_sum2[e,j] * (w - w_hat)^2
    (in_sum2 already folds in how often expert e is routed)

bpw = (k1 + k2)/d + sbits/G + 16/C
"""
import sys, math, time, json, argparse
import numpy as np
import torch
sys.path.insert(0, '/home/admin1/nord-llm/llama.cpp/gguf-py')
from gguf import GGUFReader

SRC = '/data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf'
IMAT = '/home/admin1/nord-llm/calib/qwen4-nord.imatrix'
dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True


def load_q8(t):
    """Q8_0 gguf tensor -> torch float32 (E, R, C) on GPU."""
    raw = np.asarray(t.data)
    E, R, nbytes = raw.shape
    nb = nbytes // 34
    C = nb * 32
    x = torch.from_numpy(np.ascontiguousarray(raw)).to(dev).view(E, R, nb, 34)
    d = x[..., :2].contiguous().view(torch.float16).float()       # (E,R,nb,1)
    q = x[..., 2:].contiguous().view(torch.int8).float()          # (E,R,nb,32)
    return (q * d).view(E, R, C)


def encode_q8(w):
    """torch float (E,R,C) -> numpy uint8 Q8_0 bytes (E,R,C/32*34). Chunked over experts to bound GPU memory."""
    if w.shape[0] > 16:
        return np.concatenate([encode_q8_(w[i:i + 16]) for i in range(0, w.shape[0], 16)], 0)
    return encode_q8_(w)


def encode_q8_(w):
    E, R, C = w.shape
    b = w.view(E, R, C // 32, 32)
    amax = b.abs().amax(-1, keepdim=True)
    d = amax / 127.0
    d16 = d.half()
    inv = torch.where(d16.float() > 0, 1.0 / d16.float(), torch.zeros_like(d))
    q = torch.round(b * inv).clamp(-127, 127).to(torch.int8)
    out = torch.cat([d16.view(torch.uint8).view(E, R, C // 32, 2), q.view(torch.uint8)], -1)
    return out.view(E, R, C // 32 * 34).cpu().numpy()


_H = {}
def hadamard(n):
    if n not in _H:
        h = torch.ones(1, 1)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[n] = (h / math.sqrt(n)).to(dev)
    return _H[n]


def rotate(w, hb, inverse=False):
    if not hb:
        return w
    E, R, C = w.shape
    H = hadamard(hb)
    x = w.reshape(-1, hb)
    x = x @ (H.T if inverse else H)   # H symmetric for Sylvester; kept explicit
    return x.view(E, R, C)


def weighted_kmeans(V, Wt, K, iters, init=None, seed=0):
    """V (N,d) data, Wt (N,d) nonneg per-coordinate weights. Returns codebook (K,d)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    N, d = V.shape
    if init is None:
        p = Wt.sum(1)
        idx = torch.multinomial(p / p.sum(), K, replacement=False, generator=g)
        C = V[idx].clone()
    else:
        C = init.clone()
    for it in range(iters):
        a = assign(V, Wt, C)
        num, den = seg_sums(a, K, Wt * V, Wt)
        empty = den.sum(1) == 0
        C = torch.where(den > 0, num / den.clamp_min(1e-30), C)
        if empty.any():  # re-seed dead codewords on worst-served points
            r = ((V - C[a]) ** 2 * Wt).sum(1)
            ne_ = int(empty.sum()); far = torch.topk(r, min(ne_, N)).indices
            if ne_ > N:   # fewer points than dead codewords: repeat the worst-served points
                far = far[torch.arange(ne_, device=far.device) % far.numel()]
            C[empty] = V[far]
    return C


def seg_sums(a, K, *xs):
    """Per-codeword sums of each x (N,d) over assignment a (N,). Deterministic at index_add_ speed: the sums run in
    int64 fixed point (integer atomics are order-independent; float atomics made the encoder give different bytes
    on every run). Scale puts max|x| at 2^62/N so no sum can overflow; resolution stays far below fp32's."""
    out = []
    n = max(int(a.shape[0]), 1)
    for x in xs:
        m = float(x.abs().max()) if x.numel() else 0.0
        if m == 0.0:
            out.append(torch.zeros(K, x.shape[1], device=dev)); continue
        sc = 2.0 ** (62 - n.bit_length()) / m
        q = torch.round(x.double() * sc).long()
        out.append((torch.zeros(K, x.shape[1], dtype=torch.long, device=dev).index_add_(0, a, q).double() / sc).float())
    return out


def assign(V, Wt, C, chunk=1 << 17):
    out = torch.empty(V.shape[0], dtype=torch.long, device=dev)
    C2 = (C * C).T.contiguous()          # (d,K)
    Ct = C.T.contiguous()
    for i in range(0, V.shape[0], chunk):
        v = V[i:i + chunk]; w = Wt[i:i + chunk]
        dist = w @ C2 - 2.0 * (w * v) @ Ct
        out[i:i + chunk] = dist.argmin(1)
    return out


class Cfg:
    def __init__(self, d=8, k1=12, k2=0, G=32, sbits=4, hb=0, iters=12, sample=1 << 21, rounds=2, pe=0, nc=1):
        self.__dict__.update(dict(d=d, k1=k1, k2=k2, G=G, sbits=sbits, hb=hb, iters=iters, sample=sample, rounds=rounds, pe=pe, nc=nc))

    def bpw(self, C):
        return (self.k1 + self.k2) / self.d + (self.sbits + math.log2(self.nc)) / self.G + 16.0 / C

    def name(self):
        s = f'd{self.d}k{self.k1}' + (f'+{self.k2}' if self.k2 else '') + f'G{self.G}s{self.sbits}'
        return s + (f'H{self.hb}' if self.hb else '') + ('PE' if self.pe else '') + (f'NC{self.nc}' if self.nc > 1 else '')


def quant_scales(s, sbits, C, G):
    """s (E,R,ng) >=0 -> quantized with per-row fp16 max and sbits linear codes (k+1)/2^sbits."""
    L = 2 ** sbits
    smax = s.amax(-1, keepdim=True).half().float().clamp_min(1e-12)
    k = torch.clamp(torch.round(s / smax * L - 1), 0, L - 1)
    return smax * (k + 1) / L


def vq_tensor(W, imp, cfg, seed=0):
    if cfg.pe:   # one codebook per expert (tiny codebooks: 32 B for d2k4, 256 B for d4k6)
        import copy
        c = copy.copy(cfg); c.pe = 0; c.sample = min(cfg.sample, 1 << 17)
        return torch.cat([vq_tensor_(W[e:e + 1], imp[e:e + 1], c, seed) for e in range(W.shape[0])], 0)
    if cfg.nc > 1:
        return vq_multi(W, imp, cfg, seed)
    return vq_tensor_(W, imp, cfg, seed)


def vq_multi(W, imp, cfg, seed=0, ret_state=False):
    """nc codebooks per tensor; every scale group (G weights) picks one (log2(nc) bits/group)."""
    E, R, C = W.shape
    d, G, nc = cfg.d, cfg.G, cfg.nc
    ng = C // G
    Wg = W.view(E, R, ng, G); Ig = imp.view(E, 1, ng, G)
    s = torch.sqrt((Ig * Wg * Wg).sum(-1) / Ig.sum(-1).clamp_min(1e-30) + 1e-20)
    sq = quant_scales(s, cfg.sbits, C, G)
    g = torch.Generator(device=dev).manual_seed(seed)
    # init group->codebook by sorted kurtosis-like statistic (peaky vs flat groups)
    Vn = Wg / sq.unsqueeze(-1)
    stat = (Ig * Vn.abs() ** 4).sum(-1) / (Ig * Vn ** 2).sum(-1).clamp_min(1e-30) ** 2 * (Ig.sum(-1))
    qs = torch.quantile(stat.flatten()[torch.randint(0, stat.numel(), (1 << 20,), device=dev, generator=g)].float(),
                        torch.linspace(0, 1, nc + 1, device=dev)[1:-1])
    sel = torch.bucketize(stat, qs)                     # (E,R,ng)
    cbs = [None] * nc
    for rnd in range(cfg.rounds + 1):
        Vn = Wg / sq.unsqueeze(-1)
        Wt = (Ig * sq.unsqueeze(-1) ** 2).expand(E, R, ng, G)
        Vf = Vn.reshape(-1, G); Wf = Wt.reshape(-1, G); self_ = sel.reshape(-1)
        best = None; Qg = None; newsel = torch.zeros_like(sel)
        for c in range(nc):
            m = self_ == c
            V = Vf[m].reshape(-1, d); Wv = Wf[m].reshape(-1, d)
            if V.shape[0] > 0:
                p = Wv.sum(1); cdf = torch.cumsum(p.double(), 0); cdf /= cdf[-1].clone()
                n = min(cfg.sample, V.shape[0])
                sidx = torch.searchsorted(cdf, torch.rand(n, generator=g, device=dev, dtype=torch.float64)).clamp_max(V.shape[0] - 1)
                cbs[c] = weighted_kmeans(V[sidx], Wv[sidx], 2 ** cfg.k1, cfg.iters, init=cbs[c], seed=seed + c)
            if cbs[c] is None:
                continue
            a = assign(Vf.reshape(-1, d), Wf.reshape(-1, d), cbs[c])
            Q = cbs[c][a].view(E, R, ng, G)
            e = (Wt * (Vn - Q) ** 2).sum(-1)
            if best is None:
                best, Qg = e, Q
            else:
                b = e < best
                best = torch.where(b, e, best); Qg = torch.where(b.unsqueeze(-1), Q, Qg); newsel[b] = c
            del Q, e, a
        sel = newsel
        s_opt = ((Ig * Wg * Qg).sum(-1) / (Ig * Qg * Qg).sum(-1).clamp_min(1e-30)).clamp_min(0)
        sq = quant_scales(s_opt, cfg.sbits, C, G)
    if ret_state:
        return cbs, sel, s_opt
    return (Qg * sq.unsqueeze(-1)).view(E, R, C)


def vq_tensor_(W, imp, cfg, seed=0):
    """W (E,R,C) float32, imp (E,C) weights >=0. Returns W_hat (E,R,C) and stats."""
    E, R, C = W.shape
    d, G = cfg.d, cfg.G
    Wr = rotate(W, cfg.hb)
    if cfg.hb:   # diag of H diag(imp) H^T = block mean
        impr = imp.view(E, C // cfg.hb, cfg.hb).mean(-1, keepdim=True).expand(E, C // cfg.hb, cfg.hb).reshape(E, C)
    else:
        impr = imp
    ng = C // G
    Wg = Wr.view(E, R, ng, G)
    Ig = impr.view(E, 1, ng, G)
    # initial scale: weighted rms per group
    s = torch.sqrt((Ig * Wg * Wg).sum(-1) / Ig.sum(-1).clamp_min(1e-30) + 1e-20)      # (E,R,ng)
    sq = quant_scales(s, cfg.sbits, C, G)

    def flat(Vn, sq_):
        V = Vn.reshape(-1, d)
        Wt = (Ig * sq_.unsqueeze(-1) ** 2).expand(E, R, ng, G).reshape(-1, d)
        return V, Wt

    g = torch.Generator(device=dev).manual_seed(seed)
    cb1 = cb2 = None
    for rnd in range(cfg.rounds):
        Vn = Wg / sq.unsqueeze(-1)
        V, Wt = flat(Vn, sq)
        N = V.shape[0]
        p = Wt.sum(1)
        cdf = torch.cumsum(p.double(), 0); cdf /= cdf[-1].clone()
        sidx = torch.searchsorted(cdf, torch.rand(min(cfg.sample, N), generator=g, device=dev, dtype=torch.float64)).clamp_max(N - 1)
        cb1 = weighted_kmeans(V[sidx], Wt[sidx], 2 ** cfg.k1, cfg.iters, init=cb1, seed=seed)
        a1 = assign(V, Wt, cb1)
        # one full-data Lloyd update
        K = 2 ** cfg.k1
        num = torch.zeros(K, d, device=dev).index_add_(0, a1, Wt * V)
        den = torch.zeros(K, d, device=dev).index_add_(0, a1, Wt)
        cb1 = torch.where(den > 0, num / den.clamp_min(1e-30), cb1)
        a1 = assign(V, Wt, cb1)
        Q = cb1[a1]
        if cfg.k2:
            Rres = V - Q
            cb2 = weighted_kmeans(Rres[sidx], Wt[sidx], 2 ** cfg.k2, cfg.iters, init=cb2, seed=seed + 1)
            a2 = assign(Rres, Wt, cb2)
            Q = Q + cb2[a2]
        del V, Wt
        Qg = Q.view(E, R, ng, G)
        # LS-optimal scale for the chosen codes, then requantize scale
        s_opt = (Ig * Wg * Qg).sum(-1) / (Ig * Qg * Qg).sum(-1).clamp_min(1e-30)
        s_opt = s_opt.clamp_min(0)
        sq = quant_scales(s_opt, cfg.sbits, C, G)
    What = (Qg * sq.unsqueeze(-1)).view(E, R, C)
    What = rotate(What, cfg.hb, inverse=True)
    return What


def imatrix_weights(im, name, E, C, floor=0.01):
    s2 = torch.from_numpy(np.asarray(im[name + '.in_sum2'].data, dtype=np.float32).reshape(E, C).copy()).to(dev)
    cnt = torch.from_numpy(np.asarray(im[name + '.counts'].data, dtype=np.float32).reshape(E).copy()).to(dev)
    # floor so never-routed experts still get a sane fit (1% of layer-average energy)
    mean_col = s2.sum(0, keepdim=True) / max(float(cnt.sum()), 1.0)        # E[x^2] averaged over routed tokens
    flo = floor * mean_col * (cnt.sum() / E)
    return s2 + flo, cnt


def rel_err(W, What, imp):
    num = den = 0.0
    for i in range(0, W.shape[0], 16):
        Wi, Qi, Ii = W[i:i + 16], What[i:i + 16], imp[i:i + 16].unsqueeze(1)
        num += float((Ii * (Wi - Qi) ** 2).sum()); den += float((Ii * Wi * Wi).sum())
    return num / den


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='0,13,26,39')
    ap.add_argument('--types', default='gate,up,down')
    ap.add_argument('--cfgs', default='d8k12G32s4')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    r = GGUFReader(SRC)
    T = {t.name: t for t in r.tensors}
    im = {t.name: t for t in GGUFReader(IMAT).tensors}
    res = []
    for L in [int(x) for x in a.layers.split(',')]:
        for ty in a.types.split(','):
            name = f'blk.{L}.ffn_{ty}_exps.weight'
            W = load_q8(T[name])
            E, R, C = W.shape
            imp, cnt = imatrix_weights(im, name, E, C)
            for cs in a.cfgs.split(';'):
                cfg = eval('Cfg(' + cs + ')')
                t0 = time.time()
                What = vq_tensor(W, imp, cfg)
                e = rel_err(W, What, imp)
                row = dict(layer=L, type=ty, cfg=cfg.name(), bpw=round(cfg.bpw(C), 4), relerr=e, sec=round(time.time() - t0, 1))
                print(json.dumps(row), flush=True)
                res.append(row)
                del What
            del W
            torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
