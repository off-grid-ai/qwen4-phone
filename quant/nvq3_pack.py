#!/usr/bin/env python3
"""Write an NVQ3 expert side file (per-expert format, offset and size) for the nord engine.

NVQ3 layout (little endian):
  char magic[4] = "NVQ3"; u32 version = 1; u32 n_layer; u32 n_expert;
  n_layer*3 x {u32 M, u32 K}                           tensors in (layer, gate/up/down) order
  n_layer*3*n_expert x {u8 fmt, u8 pad[3], u32 stride, u64 off, u64 bytes}   tensor-major, expert-minor
  expert blobs (64-byte aligned)
Format codes: 1 = NVQ2 (V2K4-F16 blob, exactly an NVQ2 file's expert: 512 B codebooks + M rows of 2 + K/64 + K/4 bytes).

usage:
  nvq3_pack.py IN.nvq OUT.nvq                  repack an NVQ2 file as NVQ3 (every expert format 1); the engine must give
                                               identical tokens on both files
  nvq3_pack.py IN.nvq OUT.nvq --verify         also re-read OUT and compare every expert blob to IN
"""
import sys, struct, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--verify', action='store_true')
a = ap.parse_args()

src = np.memmap(a.inp, np.uint8, 'r')
magic, ver, L, E = struct.unpack_from('<4sIII', src, 0)
assert magic == b'NVQ2', 'input must be an NVQ2 file'
ents = [struct.unpack_from('<IIQQ', src, 16 + 24 * i) for i in range(L * 3)]

hdr = struct.pack('<4sIII', b'NVQ3', 1, L, E)
ten = b''.join(struct.pack('<II', M, K) for M, K, _, _ in ents)
n_exp = L * 3 * E
data0 = len(hdr) + len(ten) + 24 * n_exp
data0 = (data0 + 63) // 64 * 64
dirs = []; off = data0
for M, K, o, bpe in ents:
    stride = 2 + K // 64 + K // 4
    assert bpe == 512 + M * stride
    for e in range(E):
        dirs.append(struct.pack('<B3xIQQ', 1, stride, off, bpe)); off += (bpe + 63) // 64 * 64
with open(a.out, 'wb') as f:
    f.write(hdr); f.write(ten); f.write(b''.join(dirs)); f.write(b'\0' * (data0 - f.tell()))
    for M, K, o, bpe in ents:
        pad = (bpe + 63) // 64 * 64 - bpe
        for e in range(E):
            f.write(src[o + e * bpe: o + (e + 1) * bpe].tobytes())
            if pad: f.write(b'\0' * pad)
    assert f.tell() == off
print(f'wrote {a.out}: {L} layers x {E} experts, {off / 1e9:.3f} GB')

if a.verify:
    dst = np.memmap(a.out, np.uint8, 'r')
    base = len(hdr) + len(ten)
    for i, (M, K, o, bpe) in enumerate(ents):
        for e in range(E):
            fmt, stride, eo, nb = struct.unpack_from('<B3xIQQ', dst, base + 24 * (i * E + e))
            assert fmt == 1 and nb == bpe and np.array_equal(dst[eo:eo + nb], src[o + e * bpe:o + (e + 1) * bpe]), (i, e)
    print('verify: every expert blob identical')
