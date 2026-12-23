#!/usr/bin/env python3
"""Prune routed experts in a Qwen4 (qwen4exp) GGUF to the kept set of a keep json (train_k4.py --keep-n). Based on tools/prune_experts.py.

Scores each expert per layer from an llama-imatrix GGUF (counts + sum of squared
inputs to ffn_down_exps ~ REAP-style "how often x how hard"), keeps the top K,
slices ffn_{gate,up,down}_exps and the router ffn_gate_inp, and writes a new GGUF
with expert_count = K. Everything else is copied untouched.

usage: prune_keep.py IN.gguf KEEP.json|- OUT.gguf K [--shexp SIDE.gguf]
"""
import sys, json, argparse
import numpy as np
sys.path.insert(0, '/home/admin1/nord-llm/llama.cpp/gguf-py')
import gguf
from gguf import GGUFReader, GGUFWriter, GGUFValueType

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('keep', help="keep json, or '-' for no pruning"); ap.add_argument('out'); ap.add_argument('k', type=int)
ap.add_argument('--shexp', help='side gguf whose ffn_*_shexp tensors replace these (widened shared expert, train_k4.py --shexp-extra)')
a = ap.parse_args()

r = GGUFReader(a.inp)
arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
n_exp = int(r.fields[f'{arch}.expert_count'].parts[-1][0])
n_layer = int(r.fields[f'{arch}.block_count'].parts[-1][0])
K = a.k
assert 0 < K <= n_exp

keep = np.array(json.load(open(a.keep))['keep']) if a.keep != '-' else np.tile(np.arange(n_exp), (n_layer, 1))
assert keep.shape == (n_layer, K), keep.shape
SHX = {t.name: t for t in GGUFReader(a.shexp).tensors} if a.shexp else {}
SHW = int(SHX['blk.0.ffn_gate_shexp.weight'].shape[1]) if SHX else None

# --- write pruned gguf ---
w = GGUFWriter(a.out, arch=arch, use_temp_file=False)
for name, f in r.fields.items():
    if name.startswith('GGUF.') or name == 'general.architecture':
        continue
    vt = f.types[0]
    if name == f'{arch}.expert_count':
        w.add_uint32(name, K); continue
    if name == f'{arch}.expert_shared_feed_forward_length' and SHW:
        w.add_uint32(name, SHW); continue
    if name == f'{arch}.expert_used_count':
        w.add_uint32(name, min(int(f.parts[-1][0]), K)); continue
    if vt == GGUFValueType.ARRAY:
        sub = f.types[-1]
        if sub == GGUFValueType.STRING:
            vals = [bytes(f.parts[i]).decode('utf-8', 'replace') for i in f.data]
        else:
            vals = [f.parts[i][0].item() for i in f.data]
        w.add_key_value(name, vals, GGUFValueType.ARRAY, sub_type=sub)
    elif vt == GGUFValueType.STRING:
        w.add_string(name, bytes(f.parts[-1]).decode('utf-8', 'replace'))
    else:
        w.add_key_value(name, f.parts[-1][0].item(), vt)

EXP = ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight')
for t in r.tensors:
    if t.name in SHX:
        x = SHX[t.name]; w.add_tensor(t.name, np.asarray(x.data), raw_dtype=x.tensor_type); continue
    data = t.data
    if t.name.startswith('blk.') and (t.name.endswith(EXP) or t.name.endswith('ffn_gate_inp.weight')):
        L = int(t.name.split('.')[1])
        data = np.ascontiguousarray(data[keep[L]])   # outermost dim is the expert axis
    shape = list(reversed(t.shape.tolist()))
    if t.name.startswith('blk.') and t.name.endswith(EXP + ('ffn_gate_inp.weight',)):
        shape[0] = K
    w.add_tensor(t.name, data, raw_shape=data.shape if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16) and False else None, raw_dtype=t.tensor_type)

w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=True); w.close()
print('wrote', a.out, 'K =', K)
