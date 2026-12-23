"""Prune a gguf's routed experts to a keep set IN PLACE with no extra disk, then compact the file.
Per layer, the kept experts (ascending ids, as train_k4.py exports) become slots 0..N-1 of ffn_{gate,up,down}_exps and
ffn_gate_inp; header patched in place (<arch>.expert_count = N, expert-axis dim = N, tensor offsets); tensor data is
shifted down front to back (every tensor only moves to a lower offset), then the file is truncated.
llama.cpp requires each tensor offset to equal the running padded size, so gaps are not allowed.
The target is consumed: it cannot go back to 256 experts.
usage: prune_inplace.py TARGET.gguf KEEP.json"""
import sys, json, os
import numpy as np
from gguf import GGUFReader

path = sys.argv[1]
r = GGUFReader(path, 'r+')
arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
align = int(r.fields['general.alignment'].parts[-1][0]) if 'general.alignment' in r.fields else 32
keep = json.load(open(sys.argv[2]))['keep']; N = len(keep[0])
f = r.fields[f'{arch}.expert_count']; E = int(f.parts[-1][0]); assert N < E, (N, E)
EXP = ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight', 'ffn_gate_inp.weight')
pad = lambda x: (x + align - 1) // align * align

data_start = r.data_offset
tens = sorted(r.tensors, key=lambda t: t.data_offset)
# 1) prune within each tensor's own bytes (kept experts to the front), patch dims
for t in tens:
    if t.name.startswith('blk.') and t.name.endswith(EXP):
        L = int(t.name.split('.')[1]); d = t.data
        assert d.shape[0] == E, (t.name, d.shape)
        d[:N] = np.array(d[keep[L]])
        dims = t.field.parts[3]; assert int(dims[-1]) == E, (t.name, dims); dims[-1] = N
f.parts[-1][0] = N
r.data.flush()
# 2) new sizes and offsets (relative to the data section)
plan = []; cur = 0
for t in tens:
    nb = int(t.n_bytes) * N // E if (t.name.startswith('blk.') and t.name.endswith(EXP)) else int(t.n_bytes)
    old = int(t.data_offset) - data_start
    assert cur <= old, (t.name, cur, old)
    plan.append((t, old, cur, nb)); cur = pad(cur + nb)
for t, old, new, nb in plan:
    t.field.parts[-1][0] = new                         # tensor-info offset (u64, relative to the data section)
r.data.flush()
mm = r.data; del r
# 3) shift data down, front to back, in 256 MB pieces (dest < src, so forward copying never overwrites unread bytes)
CH = 256 << 20
for t, old, new, nb in plan:
    if new == old: continue
    s, dpos = data_start + old, data_start + new
    for o in range(0, nb, CH):
        n = min(CH, nb - o)
        mm[dpos + o: dpos + o + n] = mm[s + o: s + o + n]
mm.flush(); del mm
os.truncate(path, data_start + cur)
print(f'pruned to {N} experts, compacted: {(data_start + cur) / 2**30:.1f} GiB')
