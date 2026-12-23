#!/usr/bin/env python3
"""k=4 recovery: end-to-end KL distillation of the phone build run at NORD_TOPK experts per token against the Q8 top-8
teacher logits (llama-perplexity --kl-divergence-base files on calibration text, same as stage 3).

Trainable (no format change on the phone):
  router   blk.L.ffn_gate_inp.weight       (256 x 2048 F32, as router-e256.gguf)          --router (default on)
  shg      blk.L.ffn_gate_inp_shexp.weight (2048 F32, shared-expert sigmoid gate)          --shg    (default on)
  nvq      NVQ2 books/logD/s of the routed experts (codes fixed, as stage 3)              --nvq
Router and shared gate run in fp32 exactly like the engine: softmax over all experts, top-k, renormalize over k.

Exports OUT.gguf = copy of TEMPLATE (F32 ffn_gate_inp + ffn_gate_inp_shexp for 40 layers, built with tools/gextract)
with the trained values written in place; it goes first in the phone's --dense list instead of router-e256.gguf.
With --nvq also OUT.nvq (same NVQ2 v1 layout).

usage: NORD_TOPK=4 train_k4.py IN.nvq OUT --template T.gguf --trunk fq-GLHi.gguf --overrides router-e256.gguf
       --data a.bin,b.bin,c.bin [--steps 600] [--lr-router 1e-4] [--lr-shg 1e-4] [--nvq --lr 1e-3]
"""
import sys, os, json, time, struct, argparse, random, shutil
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from nvq_model import build, LogitsFile, NVQExperts, HF
from gguf import GGUFReader

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out', help='output prefix: OUT.gguf (+ OUT.nvq with --nvq)')
ap.add_argument('--data', required=True); ap.add_argument('--template', required=True)
ap.add_argument('--trunk', required=True); ap.add_argument('--overrides', default='')
ap.add_argument('--steps', type=int, default=600); ap.add_argument('--val-chunks', type=int, default=8)
ap.add_argument('--val-every', type=int, default=100); ap.add_argument('--log'); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--no-router', action='store_true'); ap.add_argument('--no-shg', action='store_true')
ap.add_argument('--lr-router', type=float, default=1e-4); ap.add_argument('--lr-shg', type=float, default=1e-4)
ap.add_argument('--nvq', action='store_true'); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--exclude', default=None, help='logits file of the judge set: drop training chunks sharing a run of >= 48 tokens with it')
ap.add_argument('--warm', type=int, default=20, help='linear lr warmup steps')
ap.add_argument('--cos', action='store_true', help='cosine decay to 10%% over the run')
ap.add_argument('--keep-n', type=int, default=0, help='prune to the N experts per layer with the most routed weight at this top-k')
ap.add_argument('--keep-json', default=None, help='use this keep set (from an earlier run) instead of picking one')
ap.add_argument('--keep-chunks', type=int, default=48, help='training chunks used to pick the kept experts')
ap.add_argument('--full-nvq', action='store_true', help='with --keep-n also write OUT.full.nvq (all 256 slots) for the llama.cpp stand-in')
ap.add_argument('--shexp-extra', type=int, default=0, help='widen the shared expert by X columns (multiple of 32), trained in Q4_0')
ap.add_argument('--lr-extra', type=float, default=3e-4)
ap.add_argument('--shexp-src', default='/data/nord/nord-v0-e192.gguf', help='gguf with the phone\'s Q4_0 shared-expert bytes (kept byte-exact)')
a = ap.parse_args()
assert os.environ.get('NORD_TOPK'), 'set NORD_TOPK'
random.seed(a.seed); torch.manual_seed(a.seed)
log = open(a.log, 'a') if a.log else None
def emit(**k):
    s = json.dumps(k); print(s, flush=True)
    if log: log.write(s + '\n'); log.flush()


# ---- engine-exact fp32 router and shared-expert gate
def router_fwd(self, hidden_states):
    h = hidden_states.reshape(-1, self.hidden_dim)
    logits = F.linear(h.float(), self.w32)
    if getattr(self, 'mask', None) is not None:   # pruned experts: -inf == slicing the router (top-k renorm cancels the softmax sum)
        logits = logits.masked_fill(~self.mask, float('-inf'))
    probs = torch.softmax(logits, -1)
    top, idx = torch.topk(probs, self.top_k, dim=-1)
    top = top / top.sum(-1, keepdim=True).clamp_min(6.103515625e-5)
    if getattr(self, 'mass', None) is not None:   # keep-set selection: routed weight mass per expert
        self.mass.index_add_(0, idx.reshape(-1), top.reshape(-1).double())
    return logits, top.to(h.dtype), idx
HF.Qwen4ExpTextTopKRouter.forward = router_fwd


def q4_0_fq(W):
    """ggml Q4_0 round trip along the last dim (blocks of 32: d = max-abs-signed / -8, q = clamp(round(x/d) + 8, 0, 15)),
    with a straight-through gradient. The fp16 rounding of d is included."""
    R, C = W.shape
    b = W.reshape(R, C // 32, 32)
    i = b.abs().argmax(-1, keepdim=True)
    d = (b.gather(-1, i) / -8).half().float()
    inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
    q = torch.clamp(torch.floor(b * inv + 8.5), 0, 15)
    deq = ((q - 8) * d).reshape(R, C)
    return W + (deq - W).detach()


def pack_q4(W, kind):
    """W (R, C) float32 -> ggml block bytes (R, C/32*bytes). Q4_0 exactly as q4_0_fq (fp16 d, q = floor(x/d + 8.5));
    Q4_1: d = (max-min)/15, m = min (fp16 each), q = round((x-m)/d)."""
    R, C = W.shape; b = W.reshape(R, C // 32, 32).astype(np.float32)
    if kind == 'Q4_0':
        i = np.abs(b).argmax(-1)[..., None]
        d = (np.take_along_axis(b, i, -1) / -8).astype(np.float16)
        df = d.astype(np.float32); inv = np.where(df != 0, 1 / np.where(df != 0, df, 1), 0)
        q = np.clip(np.floor(b * inv + 8.5), 0, 15).astype(np.uint8)
        hdr = d.view(np.uint8).reshape(R, C // 32, 2)
    elif kind == 'Q4_1':
        mn, mx = b.min(-1, keepdims=True), b.max(-1, keepdims=True)
        d = ((mx - mn) / 15).astype(np.float16); m = mn.astype(np.float16)
        df = d.astype(np.float32); inv = np.where(df != 0, 1 / np.where(df != 0, df, 1), 0)
        q = np.clip(np.round((b - m.astype(np.float32)) * inv), 0, 15).astype(np.uint8)
        hdr = np.concatenate([d.view(np.uint8).reshape(R, C // 32, 2), m.view(np.uint8).reshape(R, C // 32, 2)], -1)
    else:
        raise TypeError(kind)
    qs = q[..., :16] | (q[..., 16:] << 4)
    return np.concatenate([hdr, qs], -1).reshape(R, -1)


def moe_fwd(self, hidden_states):
    bsz, sl, hd = hidden_states.shape
    h = hidden_states.view(-1, hd)
    sh = self.shared_expert(h)
    if getattr(self, 'xg', None) is not None:   # widened shared expert: extra Q4_0 columns (fake-quant, STE)
        hf = h.float()
        sh = sh + F.linear(F.silu(F.linear(hf, q4_0_fq(self.xg))) * F.linear(hf, q4_0_fq(self.xu)), q4_0_fq(self.xd)).to(sh.dtype)
    _, w, idx = self.gate(h)
    y = self.experts(h, idx, w)
    g = torch.sigmoid(F.linear(h.float(), self.shg32.unsqueeze(0)))
    return (y + (g * sh.float()).to(y.dtype)).reshape(bsz, sl, hd)
HF.Qwen4ExpTextSparseMoeBlock.forward = moe_fwd

t0 = time.time()
ovr = [x for x in a.overrides.split(',') if x]
model, cfg = build(a.inp, train_s=True, overrides=ovr, gguf_path=a.trunk)
for p in model.parameters(): p.requires_grad_(False)

# fp32 masters from the gguf files (build() stored them as bf16): later override wins, like build()
src = {t.name: t for t in GGUFReader(a.trunk).tensors}
for ov in ovr: src.update({t.name: t for t in GGUFReader(ov).tensors})
f32 = lambda n: torch.from_numpy(np.asarray(src[n].data, dtype=np.float32).copy()).cuda()
moes = [layer.mlp for layer in model.model.layers]
for L, mo in enumerate(moes):
    mo.gate.w32 = nn.Parameter(f32(f'blk.{L}.ffn_gate_inp.weight').reshape(cfg.num_experts, -1), requires_grad=not a.no_router)
    mo.shg32 = nn.Parameter(f32(f'blk.{L}.ffn_gate_inp_shexp.weight').reshape(-1), requires_grad=not a.no_shg)
R0 = [mo.gate.w32.detach().clone() for mo in moes]
if a.shexp_extra:
    X = a.shexp_extra; assert X % 32 == 0
    gx = torch.Generator(device='cuda').manual_seed(a.seed)
    for mo in moes:
        se = mo.shared_expert
        sg, su = float(se.gate_proj.weight.float().std()), float(se.up_proj.weight.float().std())
        mo.xg = nn.Parameter(torch.randn(X, cfg.hidden_size, device='cuda', generator=gx) * sg)
        mo.xu = nn.Parameter(torch.randn(X, cfg.hidden_size, device='cuda', generator=gx) * su)
        mo.xd = nn.Parameter(torch.zeros(cfg.hidden_size, X, device='cuda'))   # starts as the unchanged model
files = [LogitsFile(p) for p in a.data.split(',')]
train = [(i, c) for i, f in enumerate(files) for c in range(f.n_chunk - a.val_chunks)]
if a.exclude:   # drop training chunks sharing any 16-token run with the judge set (e.g. ho60 base logits)
    m_ = np.memmap(a.exclude, np.uint8, 'r'); nc_, _, nch_ = struct.unpack_from('<iii', m_, 8)
    ht = np.frombuffer(m_, np.int32, nch_ * nc_, 20).reshape(nch_, nc_)
    hs = {r[i:i + 16].tobytes() for r in ht for i in range(len(r) - 16)}
    n0 = len(train)
    def maxrun(row):   # longest run of tokens covered by 16-grams shared with the judge set (template boundaries stay < 48)
        cov = np.zeros(len(row), bool)
        for j in range(len(row) - 16):
            if row[j:j + 16].tobytes() in hs: cov[j:j + 16] = True
        best = cur = 0
        for v in cov: cur = cur + 1 if v else 0; best = max(best, cur)
        return best
    train = [(i, c) for i, c in train if maxrun(files[i].tokens[c]) < 48]
    emit(event='exclude', judge=a.exclude, dropped=n0 - len(train), kept=len(train))
val = [(i, c) for i, f in enumerate(files) for c in range(f.n_chunk - a.val_chunks, f.n_chunk)]
KEEP = None
if a.keep_json:
    kj = json.load(open(a.keep_json)); a.keep_n = kj['N']; KEEP = kj['keep']
    for L, mo in enumerate(moes):
        mo.gate.mask = torch.zeros(cfg.num_experts, dtype=torch.bool, device='cuda'); mo.gate.mask[torch.tensor(KEEP[L], device='cuda')] = True
    json.dump(kj, open(a.out + '.keep.json', 'w'))
    emit(event='keep', n=a.keep_n, from_json=a.keep_json)
elif a.keep_n:
    for mo in moes: mo.gate.mass = torch.zeros(cfg.num_experts, dtype=torch.float64, device='cuda')
    pick = random.Random(1).sample(train, min(a.keep_chunks, len(train)))
    with torch.no_grad():
        for fi, c in pick:
            model(input_ids=torch.from_numpy(files[fi].tokens[c].astype(np.int64)).unsqueeze(0).cuda(), use_cache=False, logits_to_keep=1)
    KEEP = []
    for mo in moes:
        m_ = mo.gate.mass; keep = torch.sort(torch.argsort(-m_)[:a.keep_n]).values
        KEEP.append(keep.tolist())
        mo.gate.mask = torch.zeros(cfg.num_experts, dtype=torch.bool, device='cuda'); mo.gate.mask[keep] = True
        mo.gate.mass = None
    json.dump({'N': a.keep_n, 'topk': cfg.num_experts_per_tok, 'keep': KEEP}, open(a.out + '.keep.json', 'w'))
    emit(event='keep', n=a.keep_n, chunks=len(pick), out=a.out + '.keep.json')

groups = []
if not a.no_router: groups.append({'params': [mo.gate.w32 for mo in moes], 'lr': a.lr_router})
if not a.no_shg: groups.append({'params': [mo.shg32 for mo in moes], 'lr': a.lr_shg})
if a.shexp_extra: groups.append({'params': [p for mo in moes for p in (mo.xg, mo.xu, mo.xd)], 'lr': a.lr_extra})
nvq = [m for m in model.modules() if isinstance(m, NVQExperts)]
NVQ3_IN = open(a.inp, 'rb').read(4) == b'NVQ3'
assert not (NVQ3_IN and KEEP), 'pruning is NVQ2-only'
if a.nvq:
    TS = [p for m in nvq for t in (m.gate, m.up, m.down) for p in (t.parts if hasattr(t, 'parts') else [t])]   # NVQ3: per group
    groups += [{'params': [t.books for t in TS], 'lr': a.lr * 0.5},
               {'params': [t.logD for t in TS], 'lr': a.lr},
               {'params': [t.s for t in TS], 'lr': a.lr * 10}]
for g in groups:
    g['base'] = g['lr']
    for p in g['params']: p.requires_grad_(True)
opt = torch.optim.Adam(groups, betas=(0.9, 0.99))

model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.train()
emit(event='start', topk=cfg.num_experts_per_tok, build_s=round(time.time() - t0), train_chunks=len(train), val_chunks=len(val),
     n_params=sum(p.numel() for g in groups for p in g['params']), gpu_gib=round(torch.cuda.memory_allocated() / 2**30, 1))


def kd_loss(fi, c, grad=True):
    f = files[fi]
    ids = torch.from_numpy(f.tokens[c].astype(np.int64)).unsqueeze(0).cuda()
    with torch.set_grad_enabled(grad):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=f.n_ctx - f.first).logits[0, :-1].float()
        lp_t = F.log_softmax(logits, -1)
        lp_b = f.logprobs(c)
        floor = lp_b <= lp_b.min(-1, keepdim=True).values + 1e-6
        p_b = lp_b.exp()
        kl_sup = (p_b * (lp_b - lp_t)).masked_fill(floor, 0).sum(-1)
        P_F = (p_b * floor).sum(-1).clamp_min(1e-12)
        Q_F = torch.logsumexp(lp_t.masked_fill(~floor, -1e30), -1)
        kl = kl_sup + P_F * (torch.log(P_F) - Q_F)
        tgt = ids[0, f.first + 1:]
        top1 = (lp_t.argmax(-1) == lp_b.argmax(-1)).float().mean()
        nll = -lp_t.gather(1, tgt.unsqueeze(1)).mean()
    return kl.mean(), float(top1), float(nll)


def validate():
    model.eval(); res = []
    with torch.no_grad():
        for fi, c in val:
            k, t1, nl = kd_loss(fi, c, grad=False); res.append((float(k), t1, nl))
    model.train()
    r = np.array(res)
    drift = float(np.mean([((mo.gate.w32 - r0).norm() / r0.norm()).item() for mo, r0 in zip(moes, R0)]))
    return dict(val_kl=float(r[:, 0].mean()), val_top1=float(r[:, 1].mean()), val_ppl=float(np.exp(r[:, 2].mean())), router_drift=drift)


def export(tag=''):
    out = a.out + tag + '.gguf'
    shutil.copyfile(a.template, out)
    r = GGUFReader(out, 'r+'); G = {t.name: t for t in r.tensors}
    for L, mo in enumerate(moes):
        for n, v in ((f'blk.{L}.ffn_gate_inp.weight', mo.gate.w32), (f'blk.{L}.ffn_gate_inp_shexp.weight', mo.shg32)):
            d = np.asarray(G[n].data); d[...] = v.detach().float().cpu().numpy().reshape(d.shape)
    r.data.flush(); del r
    if KEEP:   # phone router: N rows per layer (kept experts in ascending id order, same order as the sliced .nvq)
        from gguf import GGUFWriter
        w = GGUFWriter(a.out + tag + f'.e{a.keep_n}.gguf', arch='qwen4exp')
        for L, mo in enumerate(moes):
            w.add_tensor(f'blk.{L}.ffn_gate_inp.weight', mo.gate.w32.detach().float().cpu().numpy()[KEEP[L]].copy())
            w.add_tensor(f'blk.{L}.ffn_gate_inp_shexp.weight', mo.shg32.detach().float().cpu().numpy().copy())
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    def write_nvq(path, sl):
        E = 256 if sl is None else a.keep_n
        with open(path, 'wb') as fo:
            fo.write(struct.pack('<4sIII', b'NVQ2', 1, len(nvq), E)); dir_off = fo.tell(); fo.write(b'\0' * (len(nvq) * 3 * 24))
            ents = []
            for L, m in enumerate(nvq):
                for t in (m.gate, m.up, m.down):
                    blob = t.export_blob()
                    if sl is not None: blob = blob[sl[L]]
                    off = fo.tell(); fo.write(np.ascontiguousarray(blob).tobytes())
                    ents.append(struct.pack('<IIQQ', t.M, t.K, off, blob.shape[1]))
            fo.seek(dir_off); fo.write(b''.join(ents))
    if a.shexp_extra:   # widened shared expert: phone bytes + new blocks, one side gguf (goes first in --dense)
        from gguf import GGUFWriter, GGMLQuantizationType as QT
        S = {t.name: t for t in GGUFReader(a.shexp_src).tensors}
        w = GGUFWriter(a.out + tag + f'.shx{a.shexp_extra}.gguf', arch='qwen4exp')
        for L, mo in enumerate(moes):
            for g, Wn, cat_rows in (('gate', mo.xg, True), ('up', mo.xu, True), ('down', mo.xd, False)):
                n = f'blk.{L}.ffn_{g}_shexp.weight'; t = S[n]; tt = t.tensor_type
                old = np.asarray(t.data).view(np.uint8)
                rows = int(t.shape[1]); old = old.reshape(rows, -1)
                new = pack_q4(Wn.detach().float().cpu().numpy(), tt.name)
                data = np.concatenate([old, new], 0 if cat_rows else 1)
                w.add_tensor(n, np.ascontiguousarray(data), raw_dtype=tt)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    if a.nvq and NVQ3_IN:
        import nvq3_fmt
        NW = nvq3_fmt.NVQ3Writer(a.out + tag + '.nvq3', len(nvq), 256)
        for L, m in enumerate(nvq):
            for ti, t in enumerate((m.gate, m.up, m.down)):
                for e, (code, bl) in t.export_blobs().items(): NW.put(L, ti, e, code, bl)
        NW.close()
    elif a.nvq:
        if KEEP:
            write_nvq(a.out + tag + f'.e{a.keep_n}.nvq', KEEP)
            if a.full_nvq: write_nvq(a.out + tag + '.full.nvq', None)
        else:
            write_nvq(a.out + tag + '.nvq', None)
    return out


emit(event='val', step=0, **validate(), sec=round(time.time() - t0))
best = None; order = []
for step in range(1, a.steps + 1):
    sc = min(1.0, step / a.warm) if a.warm else 1.0
    if a.cos: sc *= 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / a.steps))
    for g in opt.param_groups: g['lr'] = g['base'] * sc
    if not order: order = train[:]; random.shuffle(order)
    fi, c = order.pop()
    loss, t1, _ = kd_loss(fi, c)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % 10 == 0: emit(event='step', step=step, kl=round(float(loss), 5), top1=round(t1, 4), sec=round(time.time() - t0))
    if step % a.val_every == 0 or step == a.steps:
        v = validate(); emit(event='val', step=step, **v, sec=round(time.time() - t0))
        if best is None or v['val_kl'] < best:
            best = v['val_kl']; emit(event='export', step=step, out=export())
emit(event='done', best_val_kl=best, minutes=round((time.time() - t0) / 60, 1))
