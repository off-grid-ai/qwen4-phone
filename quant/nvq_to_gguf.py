#!/usr/bin/env python3
"""Write one standard GGUF whose routed experts are NVQ2 (ggml type 142), for llama.cpp with the OGAI-E NVQ2 patch.

  nvq_to_gguf.py SRC.gguf EXPERTS.nvq OUT.gguf

Every tensor of SRC.gguf is copied as is, except blk.L.ffn_{gate,up,down}_exps.weight for the layers in the .nvq file:
those become NVQ2 [K, M, E] plus a companion blk.L.ffn_X_exps.scale int8 [512, E] holding each expert's 16 codebooks.
Metadata (all KV pairs) is copied byte for byte. SRC may be any shard of a split GGUF: the output is one file
(split.* keys dropped).

NVQ2 block (256 weights, 70 bytes): fp16 d | 4 meta (lo nibble scale, hi nibble book) | 64 code bytes.
A .nvq row (fp16 D | K/64 meta | K/4 codes) becomes K/256 blocks with d = D, meta[4b:4b+4], codes[64b:64b+64].
"""
import os, sys, struct
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_io

GGML_TYPE_I8, GGML_TYPE_NVQ2, QK = 24, 142, 256


def nvq_dir(path):
    with open(path, 'rb') as f:
        magic, ver, n_layer, n_expert = struct.unpack('<4sIII', f.read(16))
        assert magic == b'NVQ2' and ver == 1, (magic, ver)
        ents = [struct.unpack('<IIQQ', f.read(24)) for _ in range(n_layer * 3)]
    out = {}
    for i, (M, K, off, bpe) in enumerate(ents):
        if M == 0:
            continue
        L, ty = divmod(i, 3)
        out[f'blk.{L}.ffn_{("gate", "up", "down")[ty]}_exps.weight'] = (M, K, off, bpe)
    return n_expert, out


def tensor_index(path):
    """Minimal GGUF v3 tensor directory reader that needs no type table (gguf-py rejects type 142).
    -> (data_start, {name: (dims, ggml_type, rel_offset)})"""
    f = open(path, 'rb')
    rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
    magic, ver, n_t, n_kv = rd('4sIQQ'); assert magic == b'GGUF' and ver == 3
    scal = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    def skip(t):
        if t == 8:
            f.seek(rd('Q')[0], 1)
        elif t == 9:
            at, n = rd('IQ')
            if at in scal:
                f.seek(struct.calcsize(scal[at]) * n, 1)
            else:
                for _ in range(n):
                    skip(at)
        else:
            f.seek(struct.calcsize(scal[t]), 1)
    align = 32
    for _ in range(n_kv):
        k = f.read(rd('Q')[0]).decode(); t = rd('I')[0]
        if k == 'general.alignment' and t == 4:
            align = rd('I')[0]
        else:
            skip(t)
    out = {}
    for _ in range(n_t):
        nm = f.read(rd('Q')[0]).decode(); nd = rd('I')[0]
        dims = list(rd(f'{nd}Q')); ty, off = rd('IQ'); out[nm] = (dims, ty, off)
    start = (f.tell() + align - 1) // align * align
    return start, out


def to_blocks(blob, M, K):
    """blob: [E, 512 + M*rb] uint8 -> (books [E, 512] int8, blocks [E, M, K/256*70] uint8)"""
    E = blob.shape[0]; nch = K // 64; nb = K // QK; rb = 2 + nch + K // 4
    books = blob[:, :512].view(np.int8)
    rows = blob[:, 512:].reshape(E, M, rb)
    d = rows[:, :, 0:2]
    meta = rows[:, :, 2:2 + nch].reshape(E, M, nb, 4)
    codes = rows[:, :, 2 + nch:].reshape(E, M, nb, 64)
    blk = np.concatenate([np.broadcast_to(d[:, :, None, :], (E, M, nb, 2)), meta, codes], axis=3)
    return books, np.ascontiguousarray(blk).reshape(E, M, nb * 70)


def main(src_path, nvq_path, out_path, quiet=False):
    """src_path: a GGUF or any shard of a split GGUF (written out as one file, split.* keys dropped)."""
    md = gguf_io.open_model(src_path)
    n_expert, nvq = nvq_dir(nvq_path)
    n_kv, kv = gguf_io.kv_blob(md)

    cache = {}
    def blocks_of(name):
        if name not in cache:
            cache.clear()
            M, K, o, bpe = nvq[name]
            blob = np.fromfile(nvq_path, dtype=np.uint8, count=n_expert * bpe, offset=o).reshape(n_expert, bpe)
            cache[name] = to_blocks(blob, M, K)
        return cache[name]

    plan = []  # (name, dims, type, nbytes, get_bytes)
    for t in md.tensors:
        dims = [int(x) for x in t.shape]  # ggml order [ne0, ne1, ...]
        if t.name in nvq:
            M, K, off, bpe = nvq[t.name]
            assert dims[:2] == [K, M] and dims[2] == n_expert, (t.name, dims, K, M, n_expert)
            nm = t.name
            plan.append((nm, dims, GGML_TYPE_NVQ2, n_expert * M * (K // QK) * 70,
                         lambda nm=nm: blocks_of(nm)[1].reshape(-1)))
            plan.append((nm[:-len('weight')] + 'scale', [512, n_expert], GGML_TYPE_I8, 512 * n_expert,
                         lambda nm=nm: blocks_of(nm)[0].view(np.uint8).reshape(-1)))
        else:
            plan.append((t.name, dims, int(t.tensor_type), int(t.n_bytes),
                         lambda t=t: np.asarray(t.data).view(np.uint8).reshape(-1)))

    def log(name, dims, ty, nbytes):
        if ty in (GGML_TYPE_NVQ2, GGML_TYPE_I8) and name.endswith(('_exps.weight', '_exps.scale')) and not quiet:
            print(f'{name}: {"nvq2" if ty == GGML_TYPE_NVQ2 else "books"} {dims} {nbytes / 2**20:.1f} MiB', flush=True)
    gguf_io.write_gguf(out_path, n_kv, kv, plan, md.alignment, log)
    if not quiet:
        print('wrote', out_path)


if __name__ == '__main__':
    main(*sys.argv[1:4])
