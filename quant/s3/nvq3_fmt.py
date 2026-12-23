"""NVQ3 expert blobs for multi-codebook VQ tiers (dXkY), plus a writer for the NVQ3 side file.

Format code 1   = NVQ2 blob (d2k4, the live v3hi experts), unchanged.
Format code 0xDK = dXkY with D = X (vector dim) and K = Y (bits per code), e.g. 0x26 d2k6, 0x47 d4k7, 0x46 d4k6, 0x25 d2k5.
dXkY blob:
  books  int8 [16 books][X coords][2^Y entries]            (coordinate-major per book, like NVQ2)
  rows   M x { fp16 D, K/64 meta bytes (s-1 | book << 4), K*Y/X/8 code bytes }
         codes: one Y-bit code per X-tuple of inputs, packed LSB-first into a little-endian bit stream per row
  weight[r, 64g + X*t + c] = D[r] * s[r,g] * books[book[r,g]][c][code[r, 16g/... t]]
Row stride = 2 + K/64 + K*Y/X/8 bytes; blob = 16 * X * 2^Y + M * stride bytes (same as mix_build.blob_bytes).
"""
import struct
import numpy as np
import torch

DEV = 'cuda'


def fmt_code(f):
    if f in ('base', 'nvq2', 'd2k4'): return 1
    d, k = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
    return (d << 4) | k


def fmt_dk(code):
    return (2, 4) if code == 1 else (code >> 4, code & 15)


def stride_of(code, K):
    d, k = fmt_dk(code)
    return 2 + K // 64 + K * k // d // 8


def blob_bytes(code, M, K):
    d, k = fmt_dk(code)
    return 16 * d * 2 ** k + M * stride_of(code, K)


def pack_bits(codes, k):
    """codes (..., n) long < 2^k -> uint8 (..., n*k/8), LSB-first bit stream."""
    n = codes.shape[-1]
    bits = ((codes.unsqueeze(-1) >> torch.arange(k, device=codes.device)) & 1).reshape(*codes.shape[:-1], n * k)
    bits = bits.view(*codes.shape[:-1], n * k // 8, 8)
    return (bits << torch.arange(8, device=codes.device)).sum(-1).to(torch.uint8)


def unpack_bits(b, k, n):
    bits = ((b.long().unsqueeze(-1) >> torch.arange(8, device=b.device)) & 1).reshape(*b.shape[:-1], -1)[..., :n * k]
    return (bits.view(*b.shape[:-1], n, k) << torch.arange(k, device=b.device)).sum(-1)


def quantize_state(cbs, sel, s_opt, d, k):
    """vq_multi state -> int8 books (16,d,2^k), row D fp16 (E,R), s levels 1..16 (E,R,ng). Returns (books_i8, D, s, bscale)."""
    K = 2 ** k
    CB = torch.stack([c if c is not None else torch.zeros(K, d, device=DEV) for c in cbs])     # (16,K,d)
    sb = float(CB.abs().max()) / 127.0
    books = torch.round(CB / sb).clamp(-127, 127)                                              # (16,K,d)
    smax = s_opt.amax(-1).half().float().clamp_min(1e-12)                                       # (E,R), as vq.quant_scales
    s = torch.clamp(torch.round(s_opt / smax.unsqueeze(-1) * 16 - 1), 0, 15) + 1                # (E,R,ng) 1..16
    D = (smax * sb / 16).half()                                                                  # w = D * s * book_i8
    return books, D, s, sb


def pack(books, D, s, bsel, codes, d, k):
    """books (16,K,d) int-valued, D (E,R) fp16, s (E,R,ng) 1..16, bsel (E,R,ng), codes (E,R,C/d) -> uint8 (E, bytes)."""
    E, R, ng = s.shape
    bk = books.permute(0, 2, 1).contiguous().to(torch.int8).view(torch.uint8).reshape(1, -1).expand(E, -1)   # [book][coord][entry]
    meta = ((s - 1).to(torch.uint8) | (bsel.to(torch.uint8) << 4))
    rows = torch.cat([D.contiguous().view(torch.uint8).view(E, R, 2), meta, pack_bits(codes, k)], -1)
    return torch.cat([bk, rows.reshape(E, -1)], -1)


def decode(blob, code, M, K):
    """uint8 (E, bytes) on device -> float32 (E,M,K). Exact for both format 1 (NVQ2) and dXkY.
    All E blobs must share their books (books are read from the first blob)."""
    E = blob.shape[0]
    d, k = fmt_dk(code)
    if code == 1:
        from nvq_model import NVQTensor
        t = NVQTensor(blob.cpu().numpy().reshape(-1), E, M, K).to(blob.device)
        with torch.no_grad():
            return t.weight(None, torch.float32)
    nb = 16 * d * 2 ** k
    books = blob[0, :nb].view(torch.int8).float().view(16, d, 2 ** k)
    st = stride_of(code, K); ng = K // 64
    rows = blob[:, nb:].reshape(E, M, st)
    D = rows[:, :, :2].contiguous().view(torch.float16).float().squeeze(-1)
    meta = rows[:, :, 2:2 + ng].long()
    s = ((meta & 15) + 1).float(); bsel = meta >> 4
    codes = unpack_bits(rows[:, :, 2 + ng:], k, K // d)                                          # (E,M,K/d)
    bt = books.permute(0, 2, 1)                                                                   # (16,2^k,d)
    gb = bsel.repeat_interleave(64 // d, -1)                                                      # book per tuple
    W = bt[gb, codes]                                                                             # (E,M,K/d,d)
    return W.reshape(E, M, K) * s.repeat_interleave(64, -1) * D.unsqueeze(-1)


class NVQ3Writer:
    """Collects per-(tensor, expert) blobs, writes the NVQ3 file at close()."""

    def __init__(self, path, n_layer=40, n_expert=256, shapes=((512, 2048), (512, 2048), (2048, 512))):
        self.path, self.nl, self.ne, self.shapes = path, n_layer, n_expert, shapes
        self.blobs = {}

    def put(self, L, ti, e, code, blob):
        self.blobs[(L, ti, e)] = (code, np.asarray(blob, dtype=np.uint8))

    def close(self):
        hdr = struct.pack('<4sIII', b'NVQ3', 1, self.nl, self.ne)
        ten = b''.join(struct.pack('<II', *self.shapes[ti]) for L in range(self.nl) for ti in range(3))
        data0 = (len(hdr) + len(ten) + 24 * self.nl * 3 * self.ne + 63) // 64 * 64
        dirs = []; off = data0; order = []
        for L in range(self.nl):
            for ti in range(3):
                M, K = self.shapes[ti]
                for e in range(self.ne):
                    code, b = self.blobs[(L, ti, e)]
                    assert b.size == blob_bytes(code, M, K), (L, ti, e, code, b.size)
                    dirs.append(struct.pack('<B3xIQQ', code, stride_of(code, K), off, b.size)); order.append(b)
                    off += (b.size + 63) // 64 * 64
        with open(self.path, 'wb') as f:
            f.write(hdr); f.write(ten); f.write(b''.join(dirs)); f.write(b'\0' * (data0 - f.tell()))
            for b in order:
                f.write(b.tobytes()); pad = (-b.size) % 64
                if pad: f.write(b'\0' * pad)
        return off


def read_nvq3(path):
    """-> (memmap, shapes[(M,K)] per tensor, dir[(tensor, e)] = (code, off, bytes))."""
    m = np.memmap(path, np.uint8, 'r')
    magic, ver, nl, ne = struct.unpack_from('<4sIII', m, 0); assert magic == b'NVQ3'
    shapes = [struct.unpack_from('<II', m, 16 + 8 * i) for i in range(nl * 3)]
    base = 16 + 8 * nl * 3; dr = {}
    for i in range(nl * 3):
        for e in range(ne):
            code, st, off, nb = struct.unpack_from('<B3xIQQ', m, base + 24 * (i * ne + e))
            dr[(i, e)] = (code, off, nb)
    return m, shapes, dr, nl, ne
