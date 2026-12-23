#!/usr/bin/env python3
"""Dynamic experts per token: k_t = smallest k in [kmin, kmax] whose top-k router probability mass >= p (with --rel: share of the top-kmax mass),
weights renormalized over the k_t picked (engine rule otherwise: softmax over all experts, top-k, renormalize).
Scores KL / same-top / PPL against the Q8 top-8 teacher logits on the validation chunks (last --val-chunks of each
calibration logits file, never trained on), plus the mean experts per token.

usage: eval_dynk.py NVQ --trunk T.gguf --overrides router.gguf --data a.bin,b.bin,c.bin --cfg k4,k8,p0.5,p0.6,...
       [--keep KEEP.json] (pruned candidate: experts outside the keep set are never picked)
"""
import sys, json, time, argparse, os
os.environ['NORD_TOPK'] = '8'
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import build, LogitsFile, HF
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('nvq'); ap.add_argument('--trunk', required=True); ap.add_argument('--overrides', default='')
ap.add_argument('--data', required=True); ap.add_argument('--val-chunks', type=int, default=8)
ap.add_argument('--cfg', default='k4,k8,p0.5,p0.6,p0.7,p0.8'); ap.add_argument('--kmin', type=int, default=4)
ap.add_argument('--kmax', type=int, default=8); ap.add_argument('--keep'); ap.add_argument('--log')
ap.add_argument('--rel', action='store_true', help='p is a share of the top-kmax mass, not of all experts')
ap.add_argument('--router', help='F32 router gguf to use instead (256-slot export of train_k4.py)')
a = ap.parse_args()
MODE = {'k': 8, 'p': None}; STAT = {'n': 0, 'k': 0}


def router_fwd(self, hidden_states):
    h = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(h.float(), self.w32)
    if getattr(self, 'mask', None) is not None: logits = logits.masked_fill(~self.mask, float('-inf'))
    probs = torch.softmax(logits, -1)
    top, idx = torch.topk(probs, a.kmax, dim=-1)
    if MODE['p'] is None:
        k = torch.full((top.shape[0],), MODE['k'], device=top.device)
    else:
        cum = top.cumsum(-1)
        if a.rel: cum = cum / cum[:, -1:]                       # share of the top-kmax mass (the raw top-8 mass is small: 256 experts)
        k = (cum < MODE['p']).sum(-1) + 1                       # smallest k with mass >= p
        k = k.clamp(a.kmin, a.kmax)
    keep = torch.arange(a.kmax, device=top.device)[None, :] < k[:, None]
    top = top * keep
    top = top / top.sum(-1, keepdim=True).clamp_min(6.103515625e-5)
    STAT['n'] += top.shape[0]; STAT['k'] += int(k.sum())
    return logits, top.to(h.dtype), idx                         # weight-0 slots add nothing
HF.Qwen4ExpTextTopKRouter.forward = router_fwd

ovr = [x for x in a.overrides.split(',') if x]
model, cfg = build(a.nvq, train_s=False, overrides=ovr, gguf_path=a.trunk)
src = {t.name: t for t in GGUFReader(a.trunk).tensors}
for ov in ovr + ([a.router] if a.router else []): src.update({t.name: t for t in GGUFReader(ov).tensors})
keep = json.load(open(a.keep))['keep'] if a.keep else None
for L, layer in enumerate(model.model.layers):
    g = layer.mlp.gate
    g.w32 = torch.from_numpy(np.asarray(src[f'blk.{L}.ffn_gate_inp.weight'].data, dtype=np.float32).copy()).cuda().reshape(cfg.num_experts, -1)
    if keep:
        g.mask = torch.zeros(cfg.num_experts, dtype=torch.bool, device='cuda'); g.mask[keep[L]] = True
model.eval()
files = [LogitsFile(p) for p in a.data.split(',')]
val = [(i, c) for i, f in enumerate(files) for c in range(f.n_chunk - a.val_chunks, f.n_chunk)]


@torch.no_grad()
def score():
    res = []
    for fi, c in val:
        f = files[fi]
        ids = torch.from_numpy(f.tokens[c].astype(np.int64)).unsqueeze(0).cuda()
        lp_t = F.log_softmax(model(input_ids=ids, use_cache=False, logits_to_keep=f.n_ctx - f.first).logits[0, :-1].float(), -1)
        lp_b = f.logprobs(c)
        floor = lp_b <= lp_b.min(-1, keepdim=True).values + 1e-6
        p_b = lp_b.exp()
        kl_sup = (p_b * (lp_b - lp_t)).masked_fill(floor, 0).sum(-1)
        P_F = (p_b * floor).sum(-1).clamp_min(1e-12)
        Q_F = torch.logsumexp(lp_t.masked_fill(~floor, -1e30), -1)
        kl = kl_sup + P_F * (torch.log(P_F) - Q_F)
        tgt = ids[0, f.first + 1:]
        res.append((float(kl.mean()), float((lp_t.argmax(-1) == lp_b.argmax(-1)).float().mean()), float(-lp_t.gather(1, tgt.unsqueeze(1)).mean())))
    r = np.array(res)
    return float(r[:, 0].mean()), float(r[:, 1].mean()), float(np.exp(r[:, 2].mean()))


log = open(a.log, 'a') if a.log else None
for c in a.cfg.split(','):
    if c.startswith('k'): MODE.update(k=int(c[1:]), p=None)
    else: MODE.update(p=float(c[1:]))
    STAT.update(n=0, k=0); t0 = time.time()
    kl, t1, ppl = score()
    out = dict(cfg=c, val_kl=round(kl, 4), val_top1=round(t1, 4), val_ppl=round(ppl, 4),
               avg_experts=round(STAT['k'] / max(1, STAT['n']), 3), sec=round(time.time() - t0))
    print(json.dumps(out), flush=True)
    if log: log.write(json.dumps(out) + '\n'); log.flush()
