#!/usr/bin/env python3
"""How much of SAM's web routing a hot set of H experts per layer catches: ranked by SAM's own web routing (the per-role
imatrix counts, union of roles) vs the phone pack's chat ranking (nvq-rank-chat.bin). Writes the web rank file
(engine format: int L, int E, then per layer E expert ids hottest first) for --nvq-rank.
usage: hotcover.py [OUT_RANK.bin]"""
import sys, glob, os, re, struct
import numpy as np
sys.path.insert(0, os.path.expanduser('~/nord-llm/llama.cpp/gguf-py'))
from gguf import GGUFReader

D = os.path.expanduser('~/ogad-action/rl/q4/imatrix')
def routing(p):
    out = {}
    for t in GGUFReader(p).tensors:
        m = re.match(r'blk\.(\d+)\.ffn_down_exps\.weight\.counts$', t.name)
        if m: out[int(m.group(1))] = np.asarray(t.data, np.float64).reshape(-1)
    return out
roles = {os.path.basename(p).split('.')[0]: routing(p) for p in sorted(glob.glob(f'{D}/*.imatrix.gguf'))}
L = sorted(next(iter(roles.values()))); E = len(roles[next(iter(roles))][L[0]])
web = np.stack([sum(r[l] / r[l].sum() for r in roles.values()) for l in L])        # (L, E) share of routing
web /= web.sum(1, keepdims=True)
raw = open('/data/nord/pack/hf/nvq-rank-chat.bin', 'rb').read(); nl, ne = struct.unpack_from('<ii', raw)
chat = np.frombuffer(raw, np.int32, nl * ne, 8).reshape(nl, ne)
webrank = np.argsort(-web, 1)
print('hot experts per layer -> share of SAM web routing that hits RAM (mean over layers; worst layer)')
for H in (8, 16, 24, 32, 48, 64, 96, 128, 192):
    cw = np.array([web[i, webrank[i, :H]].sum() for i in range(len(L))])
    cc = np.array([web[i, chat[i, :H]].sum() for i in range(len(L))])
    print(f'  H={H:3d}  web-ranked {cw.mean():.3f} (worst {cw.min():.3f})   chat-ranked {cc.mean():.3f} (worst {cc.min():.3f})')
out = sys.argv[1] if len(sys.argv) > 1 else '/data/nord/desk/nvq-rank-sam-web.bin'
open(out, 'wb').write(struct.pack('<ii', len(L), E) + webrank.astype(np.int32).tobytes())
print('wrote', out, 'roles', list(roles))
