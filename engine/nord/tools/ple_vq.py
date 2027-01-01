#!/usr/bin/env python3
"""PLE vector quantization for the nord engine.

The per-layer n-gram embedding table (per_layer_token_embd.weight, 128 x 160M rows, IQ4_NL = 11.0 GB) is close to iid
Gaussian, so it is coded with one global codebook: every row = fp16 scale + one k-bit code per 4 consecutive values.
  k=8  -> 34 B/row (2.125 bpw), k=10 -> 42 B/row, k=12 -> 50 B/row (3.125 bpw)
Engine types GT_PLEVQ8/10/12 (nord.h); the codebook rides along as per_layer_token_embd.codebook (F32, 4 x 2^k).

  ple_vq.py encode --k 8 SRC_Q8.gguf OUT_ple.gguf [--fq TARGET.gguf]   (GPU) k-means codebook + codes; --fq also writes the
                                                                           reconstruction (Q8_0) into a Q8_0 llama.cpp stand-in
  ple_vq.py strip TRUNK.gguf OUT.gguf                                    trunk copy without per_layer_token_embd.weight

Run the engine with the PLE file among the --dense files and the stripped trunk as -m.
Packing (little endian): k=8 one byte per code; k=12 two codes in 3 bytes (c0 | c1 << 12); k=10 four codes in 5 bytes
(c0 | c1 << 10 | c2 << 20 | c3 << 30).
"""
import sys, struct, argparse, time
import numpy as np

NAME = 'per_layer_token_embd.weight'
GT = {8: 205, 10: 206, 12: 207}
ALIGN = 32


# ---------------------------------------------------------------- minimal gguf reading/writing (byte level)
def _skip_val(b, p, t):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in fixed: return p + fixed[t]
    if t == 8: (n,) = struct.unpack_from('<Q', b, p); return p + 8 + n
    if t == 9:
        at, n = struct.unpack_from('<IQ', b, p); p += 12
        for _ in range(n): p = _skip_val(b, p, at)
        return p
    raise ValueError(f'gguf kv type {t}')


def read_header(path):
    f = open(path, 'rb'); b = f.read(64 << 20)   # header fits in 64 MB for these files
    assert b[:4] == b'GGUF'
    ver, nt, nkv = struct.unpack_from('<IQQ', b, 4); p = 24
    kv0 = p; align = ALIGN
    for _ in range(nkv):
        (kl,) = struct.unpack_from('<Q', b, p); key = b[p + 8:p + 8 + kl].decode(); p += 8 + kl
        (t,) = struct.unpack_from('<I', b, p); p += 4
        if key == 'general.alignment': (align,) = struct.unpack_from('<I', b, p)
        p = _skip_val(b, p, t)
    kvbytes = b[kv0:p]
    tens = []
    for _ in range(nt):
        (nl,) = struct.unpack_from('<Q', b, p); name = b[p + 8:p + 8 + nl].decode(); p += 8 + nl
        (nd,) = struct.unpack_from('<I', b, p); p += 4
        ne = list(struct.unpack_from(f'<{nd}Q', b, p)); p += 8 * nd
        ty, off = struct.unpack_from('<IQ', b, p); p += 12
        tens.append(dict(name=name, ne=ne, type=ty, off=off))
    data0 = (p + align - 1) // align * align
    return dict(ver=ver, nkv=nkv, kvbytes=kvbytes, tensors=tens, data0=data0, align=align)


def write_gguf(out, kvbytes, nkv, tensors, align=ALIGN):
    """tensors: list of (name, ne, type, nbytes, writer(fh)) in order."""
    hdr = bytearray(b'GGUF' + struct.pack('<IQQ', 3, len(tensors), nkv)) + kvbytes
    off = 0; offs = []
    for name, ne, ty, nb, _ in tensors:
        nm = name.encode(); hdr += struct.pack('<Q', len(nm)) + nm + struct.pack('<I', len(ne)) + struct.pack(f'<{len(ne)}Q', *ne)
        hdr += struct.pack('<IQ', ty, off); offs.append(off); off += (nb + align - 1) // align * align
    hdr += b'\0' * ((-len(hdr)) % align)
    with open(out, 'wb') as fh:
        fh.write(hdr)
        for (name, ne, ty, nb, wr), o in zip(tensors, offs):
            start = fh.tell(); wr(fh); assert fh.tell() - start == nb, name
            fh.write(b'\0' * ((-nb) % align))


def kv_u32(key, v):
    k = key.encode(); return struct.pack('<Q', len(k)) + k + struct.pack('<II', 4, v)


def kv_str(key, v):
    k = key.encode(); s = v.encode(); return struct.pack('<Q', len(k)) + k + struct.pack('<IQ', 8, len(s)) + s


def strip(trunk, out):
    h = read_header(trunk)
    keep = [t for t in h['tensors'] if t['name'] != NAME]
    assert len(keep) == len(h['tensors']) - 1, 'no PLE tensor in trunk'
    ends = sorted(t['off'] for t in h['tensors']) + [None]
    import os
    size = os.path.getsize(trunk) - h['data0']
    nxt = {o: (ends[i + 1] if ends[i + 1] is not None else size) for i, o in enumerate(ends[:-1])}
    src = open(trunk, 'rb')

    def copier(t):
        def wr(fh):
            src.seek(h['data0'] + t['off']); n = nxt[t['off']] - t['off']
            while n > 0:
                c = src.read(min(n, 64 << 20)); fh.write(c); n -= len(c)
        return wr
    # padded spans copy verbatim (sizes already include each tensor's alignment padding)
    tl = [(t['name'], t['ne'], t['type'], nxt[t['off']] - t['off'], copier(t)) for t in keep]
    write_gguf(out, h['kvbytes'], h['nkv'], tl, h['align'])


# ---------------------------------------------------------------- encoding (GPU)
def pack(codes, k):
    c = codes.astype(np.uint64)
    if k == 8: return codes.astype(np.uint8)
    if k == 12:
        a, b = c[:, 0::2], c[:, 1::2]; v = a | (b << 12)
        return np.stack([(v & 255), (v >> 8) & 255, (v >> 16) & 255], -1).astype(np.uint8).reshape(len(c), -1)
    if k == 10:
        v = c[:, 0::4] | (c[:, 1::4] << 10) | (c[:, 2::4] << 20) | (c[:, 3::4] << 30)
        return np.stack([(v >> (8 * i)) & 255 for i in range(5)], -1).astype(np.uint8).reshape(len(c), -1)
    raise ValueError(k)


def encode(a):
    import torch
    sys.path.insert(0, '/home/admin1/nord-llm/llama.cpp/gguf-py')
    from gguf import GGUFReader
    dev = 'cuda'; K = 1 << a.k
    S = [t for t in GGUFReader(a.src).tensors if t.name == NAME][0].data   # (rows, 136) Q8_0 bytes
    NR = S.shape[0]
    T = [t for t in GGUFReader(a.fq, 'r+').tensors if t.name == NAME][0].data if a.fq else None

    def deq(b):
        x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).view(-1, 4, 34)
        d = x[..., :2].contiguous().view(torch.float16).float(); q = x[..., 2:].contiguous().view(torch.int8).float()
        return (q * d).view(-1, 128)

    def assign(v, C, chunk):
        out = torch.empty(v.shape[0], dtype=torch.long, device=dev); C2 = (C * C).sum(1)
        for i in range(0, v.shape[0], chunk): out[i:i + chunk] = (C2 - 2 * v[i:i + chunk] @ C.T).argmin(1)
        return out
    chunk = max(1 << 12, (1 << 26) // K)
    g = np.random.default_rng(0)
    smp = np.sort(g.choice(NR, 1 << 18, replace=False))
    X = deq(S[smp]); V = (X / X.pow(2).mean(1, keepdim=True).sqrt()).reshape(-1, 4)
    tg = torch.Generator(device=dev).manual_seed(0)
    C = V[torch.randperm(V.shape[0], generator=tg, device=dev)[:K]].clone()
    for it in range(25):   # k-means (Lloyd), dead codewords re-seeded on the worst-served points
        idx = assign(V, C, chunk)
        num = torch.zeros(K, 4, device=dev).index_add_(0, idx, V); cnt = torch.zeros(K, device=dev).index_add_(0, idx, torch.ones_like(idx, dtype=torch.float))
        C = torch.where(cnt[:, None] > 0, num / cnt.clamp_min(1)[:, None], C)
        if (cnt == 0).any():
            r = ((V - C[idx]) ** 2).sum(1); C[cnt == 0] = V[torch.topk(r, int((cnt == 0).sum())).indices]
    C = C.half().float()
    rb = 2 + {8: 32, 10: 40, 12: 48}[a.k]
    rows = np.lib.format.open_memmap(a.out + '.rows.npy', mode='w+', dtype=np.uint8, shape=(NR, rb))
    num = den = 0.0; t0 = time.time(); CH = 1 << 20
    for i in range(0, NR, CH):
        j = min(NR, i + CH); x = deq(S[i:j])
        s = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
        idx = assign((x / s).reshape(-1, 4), C, chunk).view(j - i, 32)
        q = C[idx].view(j - i, 128)
        s2 = ((x * q).sum(1, keepdim=True) / (q * q).sum(1, keepdim=True).clamp_min(1e-12)).half()
        y = q * s2.float()
        num += float(((x - y) ** 2).sum()); den += float((x * x).sum())
        rows[i:j, :2] = s2.view(torch.int16).cpu().numpy().view(np.uint8).reshape(j - i, 2)
        rows[i:j, 2:] = pack(idx.cpu().numpy(), a.k)
        if T is not None:   # Q8_0 re-encode of the reconstruction for llama.cpp
            b = y.view(-1, 4, 32); d = (b.abs().amax(-1, keepdim=True) / 127).half()
            inv = torch.where(d.float() > 0, 1 / d.float(), torch.zeros_like(d.float()))
            qq = torch.round(b * inv).clamp(-127, 127).to(torch.int8)
            T[i:j] = torch.cat([d.view(torch.uint8).view(-1, 4, 2), qq.view(torch.uint8)], -1).view(j - i, 136).cpu().numpy()
        if (i // CH) % 16 == 0: print(f'{j}/{NR} relerr {np.sqrt(num / den):.4f} {time.time() - t0:.0f}s', flush=True)
    print(f'relerr {np.sqrt(num / den):.4f}  {rb} B/row  {rb * NR / 1e9:.2f} GB')
    cb = C.cpu().numpy().astype(np.float32)
    kv = kv_str('general.architecture', 'nord-ple') + kv_u32('nord.ple_vq.bits', a.k)
    write_gguf(a.out, kv, 2, [
        (NAME, [128, NR], GT[a.k], rb * NR, lambda fh: [fh.write(rows[i:i + (1 << 22)].tobytes()) for i in range(0, NR, 1 << 22)]),
        ('per_layer_token_embd.codebook', [4, K], 0, cb.nbytes, lambda fh: fh.write(cb.tobytes())),
    ])
    del rows
    import os; os.remove(a.out + '.rows.npy')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('encode'); e.add_argument('--k', type=int, choices=[8, 10, 12], required=True)
    e.add_argument('src'); e.add_argument('out'); e.add_argument('--fq')
    s = sp.add_parser('strip'); s.add_argument('trunk'); s.add_argument('out')
    a = ap.parse_args()
    encode(a) if a.cmd == 'encode' else strip(a.trunk, a.out)
