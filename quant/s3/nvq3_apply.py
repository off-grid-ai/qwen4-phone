#!/usr/bin/env python3
"""Decode every expert of an NVQ3 file into a llama.cpp stand-in's Q8_0 expert slots, in place (exact reconstruction).
usage: nvq3_apply.py IN.nvq3 TARGET.gguf"""
import sys
import numpy as np, torch
sys.path.insert(0, '/home/admin1/nord-llm/quant'); sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
from vq import encode_q8
import nvq3_fmt
from gguf import GGUFReader

m, shapes, dr, nl, ne = nvq3_fmt.read_nvq3(sys.argv[1])
r = GGUFReader(sys.argv[2], 'r+'); G = {t.name: t for t in r.tensors}
for L in range(nl):
    for ti, ty in enumerate(('gate', 'up', 'down')):
        M, K = shapes[L * 3 + ti]; i = L * 3 + ti
        W = torch.empty(ne, M, K, device='cuda')
        groups = {}
        for e in range(ne):   # experts decode in groups that share format and books (decode reads books from the first blob)
            code, off, nb = dr[(i, e)]; d, k = nvq3_fmt.fmt_dk(code); hb = 512 if code == 1 else 16 * d * 2 ** k
            groups.setdefault((code, bytes(m[off:off + hb])), []).append(e)
        for (code, _), es in groups.items():
            for j in range(0, len(es), 32):
                ch = es[j:j + 32]
                bl = torch.from_numpy(np.stack([np.asarray(m[dr[(i, e)][1]: dr[(i, e)][1] + dr[(i, e)][2]]) for e in ch])).cuda()
                W[torch.tensor(ch, device='cuda')] = nvq3_fmt.decode(bl, code, M, K)
        G[f'blk.{L}.ffn_{ty}_exps.weight'].data[...] = encode_q8(W)
        del W; torch.cuda.empty_cache()
    print(f'layer {L} done', flush=True)
r.data.flush()
