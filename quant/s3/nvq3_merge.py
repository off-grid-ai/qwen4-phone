#!/usr/bin/env python3
"""Merge per-layer blob dumps (mix_build.py --blobs DIR) into one NVQ3 file. usage: nvq3_merge.py DIR OUT.nvq3"""
import sys
import numpy as np
sys.path.insert(0, '/home/admin1/nord-llm/quant/s3')
import nvq3_fmt
d, out = sys.argv[1], sys.argv[2]
W = nvq3_fmt.NVQ3Writer(out)
for L in range(40):
    z = np.load(f'{d}/L{L:02d}.npz'); o = 0
    data = z['data']                       # read once: every z[key] access re-reads the array from the archive
    for ti, e, code, n in zip(z['ti'], z['e'], z['code'], z['size']):
        W.put(L, int(ti), int(e), int(code), data[o:o + n]); o += n
    del z
print(f'wrote {out}: {W.close() / 1e9:.3f} GB')
