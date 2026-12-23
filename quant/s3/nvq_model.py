import os
"""Stage 3: torch Qwen4-35B-A3B (transformers qwen4_exp) built from the llama.cpp gguf, with NVQ2 experts whose
continuous parameters (codebooks, row scales D, 4-bit group scales) are trainable while the codes stay fixed.

Weights come from the Q8_0 gguf (dense) and an NVQ2 .nvq file (routed experts). Every transform the converter
(llama.cpp conversion/qwen4exp.py + qwen.py) applied is undone here:
  * norms stored as (1 + w) for every '*norm.weight' except linear_attn.norm   -> w = g - 1
  * linear-attention V heads reordered grouped -> tiled (16 K heads, 2 V per K) -> inverse permutation
    (V rows of in_proj_qkv, in_proj_z rows, in_proj_a/b rows, A_log, dt_bias, conv1d V channels, out_proj columns)
  * A_log stored as ssm_a = -exp(A_log)                                         -> A_log = log(-ssm_a)
  * merges: attn_qkv_gate = [in_proj_qkv ; in_proj_z], ssm_beta_alpha = [b ; a], hc_*_down_inject = [down ; inject]
  * indexer q/k split from index_qk_proj                                         -> concatenated back
  * conv kernels squeezed                                                        -> unsqueeze(1)
The 160M x 128 PLE n-gram table stays in the gguf (memmap) and is gathered on the CPU.
"""
import sys, json, math, struct, inspect
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/home/admin1/nord-llm/quant')
from gguf import GGUFReader
import transformers.models.qwen4_exp.modeling_qwen4_exp as HF
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

SRC = '/data/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0.gguf'
HF_CONFIG = '/data/models/Qwen4-35B-A3B-FP8/config.json'
NB = 16


# ---------------------------------------------------------------- gguf tensors
def q8_rows_to_float(raw: np.ndarray) -> torch.Tensor:
    """raw (..., nbytes) Q8_0 rows (uint8) -> float32 (..., nbytes/34*32)."""
    x = torch.from_numpy(np.ascontiguousarray(raw))
    sh = x.shape
    nb = sh[-1] // 34
    x = x.view(*sh[:-1], nb, 34)
    d = x[..., :2].contiguous().view(torch.float16).float()
    q = x[..., 2:].contiguous().view(torch.int8).float()
    return (q * d).reshape(*sh[:-1], nb * 32)


def gguf_tensor(t, device='cpu', dtype=torch.float32) -> torch.Tensor:
    """gguf tensor -> torch (rows, cols) in torch Linear orientation (gguf ne0 = cols)."""
    ty = t.tensor_type.name
    raw = np.asarray(t.data)
    if ty == 'Q8_0':
        out = q8_rows_to_float(raw)
    elif ty == 'BF16':
        u16 = np.ascontiguousarray(raw).view(np.uint16)                  # the reader may hand raw bytes (uint8)
        out = torch.from_numpy(u16.astype(np.int32) << 16).view(torch.float32)
        out = out.reshape(*raw.shape[:-1], u16.shape[-1])
    elif ty in ('F32', 'F16'):
        out = torch.from_numpy(np.ascontiguousarray(raw).astype(np.float32))
    elif ty == 'Q4S':
        out = torch.from_numpy(q4s_dequant(np.asarray(raw), int(t.shape[1]), int(t.shape[0])))
    else:                                                                  # IQ4_NL, Q4_0, Q4_K ... (HI / GL trunks)
        import gguf.quants
        out = torch.from_numpy(np.ascontiguousarray(
            gguf.quants.dequantize(np.ascontiguousarray(raw), t.tensor_type)).astype(np.float32))
    return out.to(device=device, dtype=dtype)


# ---------------------------------------------------------------- nord-only Q4S (engine/nord/tools/dquant.c) override tensors
class RawT:
    """gguf-like tensor from a file gguf-py can't parse (custom types): name, tensor_type.name, data, shape (ne order)."""
    def __init__(self, name, tyname, data, ne):
        self.name, self.data, self.shape = name, data, ne
        self.tensor_type = type('TT', (), {'name': tyname})()


def q4s_dequant(buf: np.ndarray, M: int, K: int) -> np.ndarray:
    """Q4S: per (4-row group, 256-block) 560 B = 4 x f32 d | int8 sc at 16+4ch+r | 8 chunks x 64 B codes at 48+64ch,
    code byte 16c+4r+j: lo nibble w[r][32ch+4c+j], hi nibble w[r][32ch+16+4c+j] (signed). w = d[r]*sc[ch][r]*q."""
    nb = K // 256
    blk = buf.reshape(M // 4, nb, 560)
    d = blk[..., :16].copy().view(np.float32)                                   # (g, b, r)
    sc = blk[..., 16:48].copy().view(np.int8).reshape(M // 4, nb, 8, 4)         # (g, b, ch, r)
    cd = blk[..., 48:].reshape(M // 4, nb, 8, 4, 4, 4)                          # (g, b, ch, c, r, j)
    lo = (cd & 15).astype(np.int8); hi = (cd >> 4).astype(np.int8)
    lo = np.where(lo > 7, lo - 16, lo); hi = np.where(hi > 7, hi - 16, hi)
    q = np.concatenate([lo, hi], 3)                                             # (g, b, ch, 2*c, r, j): half*4+c
    q = q.reshape(M // 4, nb, 8, 2, 4, 4, 4).transpose(0, 5, 1, 2, 3, 4, 6)     # (g, r, b, ch, half, c, j)
    q = q.reshape(M // 4, 4, nb, 8, 32).astype(np.float32)
    scale = d.transpose(0, 2, 1)[:, :, :, None] * sc.transpose(0, 3, 1, 2).astype(np.float32)   # (g, r, b, ch)
    return (q * scale[..., None]).reshape(M, K)


def read_nord_gguf(path):
    """all tensors of a (possibly nord-typed) gguf as RawT; Q4S (202) handled, others via gguf-py types."""
    import struct as st
    b = np.memmap(path, np.uint8, mode='r'); hb = bytes(b[:64 << 20]); o = 0
    def rd(f):
        nonlocal o; v = st.unpack_from(f, hb, o); o += st.calcsize(f); return v[0]
    def rs():
        nonlocal o; n = rd('<Q'); s = hb[o:o + n].decode(); o += n; return s
    SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            et = rd('<I'); n = rd('<Q'); return [rv(et) for _ in range(n)]
        return rd('<' + SZ[t])
    o = 4; rd('<I'); nt = rd('<Q'); nkv = rd('<Q'); kv = {}
    for _ in range(nkv):
        k = rs(); kv[k] = rv(rd('<I'))
    infos = []
    for _ in range(nt):
        n = rs(); nd = rd('<I'); ne = [rd('<Q') for _ in range(nd)]; ty = rd('<I'); off = rd('<Q'); infos.append((n, ne, ty, off))
    al = kv.get('general.alignment', 32); base = (o + al - 1) // al * al
    out = {}
    for n, ne, ty, off in infos:
        if ty == 202:
            K, M = ne[0], ne[1]; nbytes = M // 4 * (K // 256) * 560
            out[n] = RawT(n, 'Q4S', b[base + off: base + off + nbytes], ne)
        else:
            raise ValueError(f'{n}: read_nord_gguf only handles Q4S (type {ty}); open standard files with GGUFReader')
    return out


# ---------------------------------------------------------------- V-head reorder inverse
def unreorder_v(x: torch.Tensor, dim: int, nk: int, r: int, hd: int) -> torch.Tensor:
    """inverse of conversion _reorder_v_heads: tiled [r, K, hd] -> grouped [K, r, hd] along dim."""
    sh = list(x.shape)
    if dim < 0: dim += len(sh)
    x = x.reshape(*sh[:dim], r, nk, hd, *sh[dim + 1:])
    perm = list(range(x.dim())); perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return x.permute(*perm).contiguous().reshape(*sh)


# ---------------------------------------------------------------- NVQ2 trainable tensors
class NVQTensor(nn.Module):
    """One NVQ2 tensor of E experts x M rows x K inputs. Trainable: books (16,16,2), logD (E,M), s (E,M,nch) with STE
    rounding to 1..16. Fixed: book id (E,M,nch) and 4-bit codes (E,M,nch,16) packed lo|hi<<4."""

    def __init__(self, blob: np.ndarray, E: int, M: int, K: int, train_s: bool = True):
        super().__init__()
        b = torch.from_numpy(np.ascontiguousarray(blob).reshape(E, -1))
        cbq = b[0, :512].view(torch.int8).view(NB, 2, 16).float().permute(0, 2, 1).contiguous()   # (book, entry, coord)
        nch = K // 64; stride = 2 + nch + K // 4
        rows = b[:, 512:].reshape(E, M, stride)
        D = rows[:, :, :2].contiguous().view(torch.float16).float().squeeze(-1)
        meta = rows[:, :, 2:2 + nch]
        self.E, self.M, self.K, self.nch = E, M, K, nch
        self.books = nn.Parameter(cbq)
        self.logD = nn.Parameter(torch.log(D.abs().clamp_min(1e-12)))
        self.register_buffer('dsign', torch.sign(D) + (D == 0).float())
        self.s = nn.Parameter(((meta & 15) + 1).float(), requires_grad=train_s)
        self.register_buffer('book', (meta >> 4).contiguous())
        self.register_buffer('codes', rows[:, :, 2 + nch:].reshape(E, M, nch, 16).contiguous())

    def weight(self, es=None, dtype=torch.bfloat16) -> torch.Tensor:
        """decode experts es (slice or index tensor) -> (len(es), M, K) in natural weight order."""
        sel = slice(None) if es is None else es
        table = self.books.reshape(NB * 16, 2).to(dtype)                    # row = book*16 + entry -> (c0, c1)
        base = (self.book[sel].to(torch.int32) * 16).unsqueeze(-1)          # (e,M,nch,1)
        c = self.codes[sel].to(torch.int32)
        plo = F.embedding(base + (c & 15), table)                           # (e,M,nch,16,2)
        phi = F.embedding(base + (c >> 4), table)
        W = torch.cat([plo[..., 0], plo[..., 1], phi[..., 0], phi[..., 1]], -1)   # (e,M,nch,64) natural order
        s = self.s[sel].to(dtype)
        sq = s + (torch.clamp(torch.round(s), 1, 16) - s).detach()
        W = W * (sq * (torch.exp(self.logD[sel]) * self.dsign[sel]).unsqueeze(-1).to(dtype)).unsqueeze(-1)
        return W.reshape(W.shape[0], self.M, self.K).to(dtype)

    @torch.no_grad()
    def export_blob(self) -> np.ndarray:
        """re-quantize to the NVQ2 byte layout: int8 books (scale folded into D), integer s, fp16 D."""
        b = self.books.detach().float(); sb = float(b.abs().max()) / 127.0
        cbq = torch.round(b / sb).clamp(-127, 127)
        D = (torch.exp(self.logD) * self.dsign * sb).half()
        s = torch.clamp(torch.round(self.s), 1, 16)
        meta = ((s - 1).to(torch.uint8) | (self.book << 4))
        rows = torch.cat([D.unsqueeze(-1).view(torch.uint8).reshape(self.E, self.M, 2), meta,
                          self.codes.reshape(self.E, self.M, -1)], -1)
        books = torch.cat([cbq[:, :, 0], cbq[:, :, 1]], -1).to(torch.int8).view(torch.uint8).reshape(1, NB * 32)
        return torch.cat([books.expand(self.E, -1), rows.reshape(self.E, -1)], -1).cpu().numpy()


class VQTensor(nn.Module):
    """One dXkY tier group (experts sharing one set of 16 books) from NVQ3 blobs. Trainable like NVQTensor: books,
    logD, s (STE 1..16); fixed: book ids and codes (one code per d-tuple)."""

    def __init__(self, blobs: np.ndarray, code: int, M: int, K: int, train_s: bool = True):
        super().__init__()
        import nvq3_fmt
        d, k = nvq3_fmt.fmt_dk(code)
        b = torch.from_numpy(np.ascontiguousarray(blobs))
        E = b.shape[0]; nb = 16 * d * 2 ** k; ng = K // 64
        self.E, self.M, self.K, self.d, self.k, self.code = E, M, K, d, k, code
        self.books = nn.Parameter(b[0, :nb].view(torch.int8).float().view(16, d, 2 ** k).permute(0, 2, 1).contiguous())  # (16,K,d)
        rows = b[:, nb:].reshape(E, M, -1)
        D = rows[:, :, :2].contiguous().view(torch.float16).float().squeeze(-1)
        meta = rows[:, :, 2:2 + ng]
        self.logD = nn.Parameter(torch.log(D.abs().clamp_min(1e-12)))
        self.register_buffer('dsign', torch.sign(D) + (D == 0).float())
        self.s = nn.Parameter(((meta & 15) + 1).float(), requires_grad=train_s)
        self.register_buffer('book', (meta >> 4).contiguous())
        codes = nvq3_fmt.unpack_bits(rows[:, :, 2 + ng:], k, K // d)
        self.register_buffer('codes', codes.to(torch.int16 if k > 8 else torch.uint8).contiguous())

    def weight(self, es=None, dtype=torch.bfloat16) -> torch.Tensor:
        sel = slice(None) if es is None else es
        nk = 2 ** self.k
        table = self.books.reshape(16 * nk, self.d).to(dtype)
        tpg = 64 // self.d
        base = (self.book[sel].to(torch.int32) * nk).repeat_interleave(tpg, -1)        # (e,M,K/d)
        W = F.embedding(base + self.codes[sel].to(torch.int32), table)                 # (e,M,K/d,d)
        s = self.s[sel].to(dtype)
        sq = s + (torch.clamp(torch.round(s), 1, 16) - s).detach()
        W = W.reshape(W.shape[0], self.M, self.K // 64, 64) * (sq * (torch.exp(self.logD[sel]) * self.dsign[sel]).unsqueeze(-1).to(dtype)).unsqueeze(-1)
        return W.reshape(W.shape[0], self.M, self.K).to(dtype)

    @torch.no_grad()
    def export_blob(self) -> np.ndarray:
        import nvq3_fmt
        b = self.books.detach().float(); sb = float(b.abs().max()) / 127.0
        books = torch.round(b / sb).clamp(-127, 127)
        D = (torch.exp(self.logD) * self.dsign * sb).half()
        s = torch.clamp(torch.round(self.s), 1, 16)
        return nvq3_fmt.pack(books, D, s, self.book, self.codes.long(), self.d, self.k).cpu().numpy()


class MixedTensor(nn.Module):
    """One expert tensor (E experts) from an NVQ3 file: groups of experts with identical format and books."""

    def __init__(self, m, dr, ti, E, M, K, train_s=True):
        super().__init__()
        groups = {}
        for e in range(E):
            code, off, nb = dr[(ti, e)]
            d_, k_ = (2, 4) if code == 1 else (code >> 4, code & 15)
            hb = 512 if code == 1 else 16 * d_ * 2 ** k_
            groups.setdefault((code, bytes(m[off:off + hb])), []).append(e)
        self.parts = nn.ModuleList(); self.idx = []
        for (code, _), es in groups.items():
            bl = np.stack([np.asarray(m[dr[(ti, e)][1]: dr[(ti, e)][1] + dr[(ti, e)][2]]) for e in es])
            self.parts.append(NVQTensor(bl.reshape(-1), len(es), M, K, train_s) if code == 1 else VQTensor(bl, code, M, K, train_s))
            self.idx.append(es)
        order = [e for es in self.idx for e in es]
        inv = torch.empty(E, dtype=torch.long); inv[torch.tensor(order)] = torch.arange(E)
        self.register_buffer('inv', inv)
        self.E, self.M, self.K = E, M, K

    def weight(self, es=None, dtype=torch.bfloat16):
        W = torch.cat([p.weight(None, dtype) for p in self.parts], 0)[self.inv]
        return W if es is None else W[es]

    @torch.no_grad()
    def export_blobs(self):
        """-> {expert: (code, uint8 blob)}"""
        out = {}
        for p, es in zip(self.parts, self.idx):
            bl = p.export_blob().reshape(len(es), -1); code = getattr(p, 'code', 1)
            for j, e in enumerate(es): out[e] = (code, bl[j])
        return out


def read_nvq_experts(path: str):
    v = np.memmap(path, np.uint8, 'r')
    magic, ver, nl, ne = struct.unpack_from('<4sIII', v, 0)
    assert magic == b'NVQ2' and ver == 1, (magic, ver)
    ents = [struct.unpack_from('<IIQQ', v, 16 + 24 * i) for i in range(3 * nl)]
    return v, ents, nl, ne


class NVQExperts(nn.Module):
    """drop-in for Qwen4ExpTextExperts with NVQ2 gate/up/down."""

    def __init__(self, v, ents, L: int, E: int, act, train_s=True):
        super().__init__()
        mk = lambda ti: NVQTensor(np.asarray(v[ents[L * 3 + ti][2]: ents[L * 3 + ti][2] + ents[L * 3 + ti][3] * E]),
                                  E, ents[L * 3 + ti][0], ents[L * 3 + ti][1], train_s)
        self.gate, self.up, self.down = mk(0), mk(1), mk(2)
        self.num_experts = E
        self.act_fn = act

    ckpt = False        # set True for training: decode + expert compute are recomputed in backward

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if self.ckpt and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._fast, hidden_states, top_k_index, top_k_weights, use_reentrant=False)
        return self._fast(hidden_states, top_k_index, top_k_weights)

    def _fast(self, hidden_states, top_k_index, top_k_weights):
        """decode all experts once (batched gather), then one matmul per expert over its sorted token slice."""
        T, k = top_k_index.shape
        dt = hidden_states.dtype
        # unbind: per-expert views whose backward is one stack (indexing W[e] would zero-fill + add a full-size
        # gradient per expert, ~40 s per training step)
        Wg, Wu, Wd = (t.weight(None, dt).unbind(0) for t in (self.gate, self.up, self.down))
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        tok = order // k
        wts = top_k_weights.reshape(-1)[order]
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        x = hidden_states[tok]
        ys = []; o = 0
        for e, c in enumerate(counts):
            if c == 0: continue
            xe = x[o:o + c]
            h = self.act_fn(xe @ Wg[e].T) * (xe @ Wu[e].T)
            ys.append((h @ Wd[e].T) * wts[o:o + c, None].to(dt)); o += c
        y = torch.cat(ys)
        return torch.zeros_like(hidden_states).index_add(0, tok, y.to(hidden_states.dtype))

    def forward_slow(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            hit = torch.unique(top_k_index)
        for e in hit.tolist():
            pos, tok = torch.where((top_k_index == e).T)
            x = hidden_states[tok]
            sl = slice(e, e + 1)
            h = self.act_fn(x @ self.gate.weight(sl, x.dtype)[0].T) * (x @ self.up.weight(sl, x.dtype)[0].T)
            y = (h @ self.down.weight(sl, x.dtype)[0].T) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


class NVQ3Experts(NVQExperts):
    def __init__(self, path_or_m, L: int, act, train_s=True):
        nn.Module.__init__(self)
        import nvq3_fmt
        m, shapes, dr, nl, ne = path_or_m if isinstance(path_or_m, tuple) else nvq3_fmt.read_nvq3(path_or_m)
        mk = lambda ti: MixedTensor(m, dr, L * 3 + ti, ne, *shapes[L * 3 + ti], train_s)
        self.gate, self.up, self.down = mk(0), mk(1), mk(2)
        self.num_experts = ne
        self.act_fn = act


# ---------------------------------------------------------------- PLE table on the CPU
class TableGather(nn.Module):
    """replaces the 160M x 128 nn.Embedding: rows gathered from the gguf memmap (Q8_0) on the CPU."""

    def __init__(self, t, device):
        super().__init__()
        self.raw = t.data                                # numpy memmap (rows, bytes per row)
        self.tt = t.tensor_type
        self.register_buffer('weight', torch.empty(0, device=device), persistent=False)   # device probe only

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        u, inv = np.unique(flat, return_inverse=True)
        if self.tt.name == 'Q8_0':
            rows = q8_rows_to_float(np.asarray(self.raw[u]))
        else:                                            # IQ4_NL table of the phone trunk
            import gguf.quants
            rows = torch.from_numpy(gguf.quants.dequantize(np.ascontiguousarray(self.raw[u]), self.tt).astype(np.float32))
        out = rows[torch.from_numpy(inv)].reshape(*ids.shape, -1)
        return out.to(self.weight.device if self.weight.device.type != 'meta' else ids.device, torch.bfloat16)


# ---------------------------------------------------------------- QSA indexer shortcut
_orig_indexer_forward = HF.Qwen4ExpTextQSAIndexer.forward


def _indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values):
    """with kv_length <= token_budget the indexer keeps every visible token (all blocks + tail), so its mask is a
    no-op; return an all-pass mask instead of the per-query Python loop. Longer contexts use the original code."""
    kv_length = attention_mask.shape[-1]
    if kv_length <= self.token_budget:
        if attention_mask.dtype == torch.bool:
            return torch.ones_like(attention_mask[:, :1])
        return torch.zeros_like(attention_mask[:, :1])
    return _orig_indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values)


HF.Qwen4ExpTextQSAIndexer.forward = _indexer_forward


# ---------------------------------------------------------------- build
def text_config():
    tc = dict(json.load(open(HF_CONFIG))['text_config'])
    sig = inspect.signature(Qwen4ExpTextConfig.__init__).parameters
    cfg = Qwen4ExpTextConfig(**{k: v for k, v in tc.items() if k in sig})
    cfg._attn_implementation = 'sdpa'
    if os.environ.get('NORD_TOPK'): cfg.num_experts_per_tok = int(os.environ['NORD_TOPK'])   # as the phone's NORD_TOPK
    return cfg


# ---------------------------------------------------------------- trainable 4-bit dense (Q4_0 / Q4_K), codes fixed
QHDR = {'Q4_0': (32, 18, 1), 'Q4_K': (256, 144, 2)}       # block elems, block bytes, fp16 header words (d[, dmin])


class DenseQ(nn.Module):
    """A gguf Q4_0/Q4_K tensor whose block headers train and whose codes stay fixed.
    Dequant is linear in the fp16 headers, so W = sum_k h_k * basis_k with the basis found by dequantizing with one-hot
    headers. Trains a multiplicative factor g per header; export writes fp16(h0*g) back into the same bytes (bit-exact
    format, loadable by llama.cpp as is)."""
    def __init__(self, t, device):
        super().__init__()
        import gguf.quants
        ty = t.tensor_type.name; be, bb, nh = QHDR[ty]
        raw = np.ascontiguousarray(np.asarray(t.data)).view(np.uint8)
        self.name, self.ty, self.shape_ = t.name, ty, (raw.shape[0], raw.shape[1] // bb * be)
        blk = raw.reshape(-1, bb)
        h0 = blk[:, :2 * nh].copy().view(np.float16).astype(np.float32)          # (nblocks, nh)
        bases = []
        for k in range(nh):
            b = blk.copy(); hk = np.zeros((blk.shape[0], nh), np.float16); hk[:, k] = 1
            b[:, :2 * nh] = hk.view(np.uint8)
            v = gguf.quants.dequantize(b.reshape(raw.shape), t.tensor_type).reshape(-1, be)
            assert np.abs(v - np.round(v)).max() == 0, 'basis not integral'
            bases.append(torch.from_numpy(np.round(v).astype(np.int16)))
        self.register_buffer('basis', torch.stack(bases, 0).to(device), persistent=False)   # (nh, nblocks, be)
        self.register_buffer('h0', torch.from_numpy(h0.T.copy()).to(device), persistent=False)  # (nh, nblocks)
        self.g = nn.Parameter(torch.ones_like(self.h0))

    def weight(self, dtype=torch.bfloat16):
        h = (self.h0 * self.g).to(torch.float16).float() + ((self.h0 * self.g) - (self.h0 * self.g).detach())  # fp16 STE
        W = (self.basis.float() * h.unsqueeze(-1)).sum(0)
        return W.reshape(self.shape_).to(dtype)

    def headers_fp16(self) -> np.ndarray:
        return (self.h0 * self.g).detach().to(torch.float16).T.contiguous().cpu().numpy()   # (nblocks, nh)


class _QParam(nn.Module):
    """parametrization: ignore the stored weight, return f(DenseQ.weight())."""
    def __init__(self, dq, fn):
        super().__init__(); self.dq = [dq]; self.fn = fn        # list: don't register dq twice as a submodule
    def forward(self, X):
        return self.fn(self.dq[0].weight(X.dtype))


def build(nvq_path: str, device='cuda', dtype=torch.bfloat16, train_s=True, gguf_path=SRC, log=print, train_dense=False, overrides=()):
    cfg = text_config()
    r = GGUFReader(gguf_path)
    G = {t.name: t for t in r.tensors}
    for ov in overrides:                                   # later files replace tensors by name (phone: routers, Q4S qkv)
        try:
            OV = {t.name: t for t in GGUFReader(ov).tensors}
        except ValueError:
            OV = read_nord_gguf(ov)
        for n, t in OV.items():
            assert n in G, (ov, n)
            G[n] = t
        log(f'override {len(OV)} tensors from {ov}')
    nk, nv_ = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    rv, hkd, hvd = nv_ // nk, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    with torch.device('meta'):
        model = HF.Qwen4ExpForCausalLM(cfg)
    m = model.model
    nvq3 = open(nvq_path, 'rb').read(4) == b'NVQ3'
    if nvq3:
        import nvq3_fmt
        N3 = nvq3_fmt.read_nvq3(nvq_path)
    else:
        v, ents, nl, ne = read_nvq_experts(nvq_path)
    act = m.layers[0].mlp.experts.act_fn
    for layer in m.layers:                                      # drop the big meta tensors before allocation
        layer.mlp.experts = nn.Module()                         # 64 GB of dense experts -> NVQ2 below
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = nn.Module()   # 20.5B-row table -> CPU gather below
    model = model.to(dtype)                                     # still meta: sets the dense dtype
    model.to_empty(device=device)                               # allocate dense weights on the device
    for L, layer in enumerate(m.layers):
        layer.mlp.experts = (NVQ3Experts(N3, L, act, train_s) if nvq3 else NVQExperts(v, ents, L, ne, act, train_s)).to(device)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = TableGather(G['per_layer_token_embd.weight'], device)
    P = dict(model.named_parameters()); B = dict(model.named_buffers())
    done = set()

    def put(name, val):
        tgt = P.get(name)
        if tgt is None: raise KeyError(name)
        assert tuple(tgt.shape) == tuple(val.shape), (name, tuple(tgt.shape), tuple(val.shape))
        with torch.no_grad(): tgt.copy_(val.to(tgt.dtype))
        done.add(name)

    g = lambda n: gguf_tensor(G[n])
    put('model.embed_tokens.weight', g('token_embd.weight'))
    put('lm_head.weight', g('output.weight'))
    put('model.hyper_connection_mixer.hc_norm.weight', g('output_hc_norm.weight') - 1)
    put('model.hyper_connection_mixer.input_mix_weight_down.weight', g('output_hc_down.weight'))
    put('model.hyper_connection_mixer.input_mix_weight_up.weight', g('output_hc_up.weight'))
    for L in range(cfg.num_hidden_layers):
        p = f'model.layers.{L}.'; b = f'blk.{L}.'
        for hf, gg in (('attn_hyper_connection', 'hc_attn'), ('mlp_hyper_connection', 'hc_ffn')):
            put(p + f'{hf}.hc_norm.weight', g(b + f'{gg}_norm.weight') - 1)
            di = g(b + f'{gg}_down_inject.weight')
            put(p + f'{hf}.input_mix_weight_down.weight', di[:cfg.hc_lowrank])
            put(p + f'{hf}.block_inject_weight.weight', di[cfg.hc_lowrank:])
            put(p + f'{hf}.input_mix_weight_up.weight', g(b + f'{gg}_up.weight'))
        if cfg.layer_types[L] == 'linear_attention':
            qkvz = g(b + 'attn_qkv_gate.weight'); nqkv = 2 * nk * hkd + nv_ * hvd
            qkv, z = qkvz[:nqkv], qkvz[nqkv:]
            qk = qkv[:2 * nk * hkd]; vv = unreorder_v(qkv[2 * nk * hkd:], 0, nk, rv, hvd)
            put(p + 'linear_attn.in_proj_qkv.weight', torch.cat([qk, vv], 0))
            put(p + 'linear_attn.in_proj_z.weight', unreorder_v(z, 0, nk, rv, hvd))
            ba = g(b + 'ssm_beta_alpha.weight')
            put(p + 'linear_attn.in_proj_b.weight', unreorder_v(ba[:nv_], 0, nk, rv, 1))
            put(p + 'linear_attn.in_proj_a.weight', unreorder_v(ba[nv_:], 0, nk, rv, 1))
            put(p + 'linear_attn.A_log', torch.log(-unreorder_v(g(b + 'ssm_a').unsqueeze(-1), 0, nk, rv, 1).squeeze(-1)))
            put(p + 'linear_attn.dt_bias', unreorder_v(g(b + 'ssm_dt.bias').unsqueeze(-1), 0, nk, rv, 1).squeeze(-1))
            conv = g(b + 'ssm_conv1d.weight')                               # (channels, kernel)
            qkc = 2 * nk * hkd
            conv = torch.cat([conv[:qkc], unreorder_v(conv[qkc:], 0, nk, rv, hvd)], 0)
            put(p + 'linear_attn.conv1d.weight', conv.unsqueeze(1))
            put(p + 'linear_attn.norm.weight', g(b + 'ssm_norm.weight'))
            put(p + 'linear_attn.out_proj.weight', unreorder_v(g(b + 'ssm_out.weight'), 1, nk, rv, hvd))
        else:
            put(p + 'self_attn.q_proj.weight', g(b + 'attn_q.weight'))
            put(p + 'self_attn.k_proj.weight', g(b + 'attn_k.weight'))
            put(p + 'self_attn.v_proj.weight', g(b + 'attn_v.weight'))
            put(p + 'self_attn.o_proj.weight', g(b + 'attn_output.weight'))
            put(p + 'self_attn.q_norm.weight', g(b + 'attn_q_norm.weight') - 1)
            put(p + 'self_attn.k_norm.weight', g(b + 'attn_k_norm.weight') - 1)
            put(p + 'self_attn.indexer.index_qk_proj.weight', torch.cat([g(b + 'indexer.q_proj.weight'), g(b + 'indexer.k_proj.weight')], 0))
            put(p + 'self_attn.indexer.q_layernorm.weight', g(b + 'indexer.q_norm.weight') - 1)
            put(p + 'self_attn.indexer.k_layernorm.weight', g(b + 'indexer.k_norm.weight') - 1)
        put(p + 'mlp.gate.weight', g(b + 'ffn_gate_inp.weight'))
        put(p + 'mlp.shared_expert.gate_proj.weight', g(b + 'ffn_gate_shexp.weight'))
        put(p + 'mlp.shared_expert.up_proj.weight', g(b + 'ffn_up_shexp.weight'))
        put(p + 'mlp.shared_expert.down_proj.weight', g(b + 'ffn_down_shexp.weight'))
        put(p + 'mlp.shared_expert_gate.weight', g(b + 'ffn_gate_inp_shexp.weight').reshape(1, -1))
        if b + 'ple_key.weight' in G:
            put(p + 'ple.key_proj.weight', g(b + 'ple_key.weight'))
            put(p + 'ple.value_proj.weight', g(b + 'ple_value.weight'))
            put(p + 'ple.conv1d.weight', g(b + 'ple_conv1d.weight').unsqueeze(1))
            for n in ('conv', 'key', 'query'):
                put(p + f'ple.norm_{n}.weight', g(b + f'ple_norm_{n}.weight') - 1)
    missing = [n for n in P if n not in done and '.mlp.experts.' not in n]
    if missing: raise RuntimeError(f'parameters not loaded: {missing[:10]} (+{len(missing) - 10 if len(missing) > 10 else 0})')
    # buffers built at init on meta (rope inv_freq, PLE hash constants) must be recomputed for real
    reinit_buffers(model, cfg, device)
    model.dense_q = nn.ModuleList()
    if train_dense:
        import torch.nn.utils.parametrize as PZ
        nqkv = 2 * nk * hkd + nv_ * hvd
        def attach(mod, gname, fn=lambda W: W):
            t = G[gname]
            if t.tensor_type.name not in QHDR: return
            dq = DenseQ(t, device); model.dense_q.append(dq)
            if isinstance(mod, tuple):
                for mm, ff in mod: PZ.register_parametrization(mm, 'weight', _QParam(dq, ff), unsafe=True)
            else:
                PZ.register_parametrization(mod, 'weight', _QParam(dq, fn), unsafe=True)
        for L, layer in enumerate(m.layers):
            b = f'blk.{L}.'
            if cfg.layer_types[L] == 'linear_attention':
                la = layer.linear_attn
                qkv_fn = lambda W: torch.cat([W[:2 * nk * hkd], unreorder_v(W[2 * nk * hkd:nqkv], 0, nk, rv, hvd)], 0)
                z_fn = lambda W: unreorder_v(W[nqkv:], 0, nk, rv, hvd)
                attach(((la.in_proj_qkv, qkv_fn), (la.in_proj_z, z_fn)), b + 'attn_qkv_gate.weight')
                attach(la.out_proj, b + 'ssm_out.weight', lambda W: unreorder_v(W, 1, nk, rv, hvd))
            else:
                attach(layer.self_attn.q_proj, b + 'attn_q.weight'); attach(layer.self_attn.o_proj, b + 'attn_output.weight')
            se = layer.mlp.shared_expert
            for hf, gg in (('gate_proj', 'gate'), ('up_proj', 'up'), ('down_proj', 'down')):
                attach(getattr(se, hf), b + f'ffn_{gg}_shexp.weight')
        log(f'train_dense: {len(model.dense_q)} Q4 tensors, {sum(d.g.numel() for d in model.dense_q)} header params')
    model.eval()
    log(f'loaded {len(done)} dense tensors + {3 * cfg.num_hidden_layers} NVQ expert tensors from {nvq_path}')
    return model, cfg


def reinit_buffers(model, cfg, device):
    """to_empty() leaves buffers uninitialised: rebuild them with the modules' own constructors on the CPU."""
    for name, mod in model.named_modules():
        bufs = dict(mod.named_buffers(recurse=False))
        if not bufs or isinstance(mod, (NVQTensor, VQTensor, MixedTensor, TableGather)):
            continue
        cls = type(mod)
        if cls is HF.Qwen4ExpTextRotaryEmbedding:
            with torch.device('cpu'):
                fresh = cls(config=cfg)
        elif cls is HF.Qwen4ExpTextNGramEmbedding:
            fresh = cls.__new__(cls); nn.Module.__init__(fresh)
            # rebuild only the hash constants (the embedding itself stays our TableGather)
            fresh.layer_multipliers = HF._build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed)
            fresh.ngram_heads_vocab_sizes = torch.tensor(mod.head_vocab_sizes, dtype=torch.long)
            fresh.ngram_heads_offsets = torch.tensor(mod.head_offsets, dtype=torch.long)
        else:
            raise RuntimeError(f'buffer owner {name} ({cls.__name__}) has no re-init rule: {list(bufs)}')
        for bn in bufs:
            setattr(mod, bn, getattr(fresh, bn).to(device))


# ---------------------------------------------------------------- llama.cpp logits files
class LogitsFile:
    """llama-perplexity --kl-divergence-base file: '_logits_', n_ctx, n_vocab, n_chunk, tokens, then per chunk
    (n_ctx - 1 - n_ctx/2) rows of nv uint16 (row = [f32 scale, f32 min_log_prob, uint16 q[n_vocab]...])."""

    def __init__(self, path):
        self.m = np.memmap(path, np.uint8, 'r')
        assert bytes(self.m[:8]) == b'_logits_'
        self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack_from('<iii', self.m, 8)
        self.tokens = np.frombuffer(self.m, np.int32, self.n_chunk * self.n_ctx, 20).reshape(self.n_chunk, self.n_ctx)
        self.first = self.n_ctx // 2
        self.rows = self.n_ctx - 1 - self.first
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.off = 20 + self.n_chunk * self.n_ctx * 4

    def logprobs(self, chunk: int, device='cuda') -> torch.Tensor:
        """(rows, n_vocab) float32 log-probs of the base model for positions first .. n_ctx-2 (predicting first+1 ..)."""
        o = self.off + chunk * self.rows * self.nv * 2
        q = torch.from_numpy(np.asarray(self.m[o: o + self.rows * self.nv * 2]).view(np.uint16).reshape(self.rows, self.nv).astype(np.int32)).to(device)
        hdr = q[:, :4].to(torch.int32).contiguous()
        lo = hdr[:, 0] | (hdr[:, 1] << 16); hi = hdr[:, 2] | (hdr[:, 3] << 16)
        scale = lo.view(torch.float32); minlp = hi.view(torch.float32)
        return q[:, 4:4 + self.n_vocab].float() * scale.unsqueeze(1) + minlp.unsqueeze(1)
