"""Write the F32 tensors of a small gguf (k4 router + shared gate, from train_k4.py) into a fake-quant stand-in, in place.
usage: apply_router.py SRC.gguf TARGET.gguf"""
import sys
import numpy as np
from gguf import GGUFReader

S = {t.name: t for t in GGUFReader(sys.argv[1]).tensors}
r = GGUFReader(sys.argv[2], 'r+'); G = {t.name: t for t in r.tensors}
for n, t in S.items():
    d = G[n]; assert d.tensor_type.name == 'F32' == t.tensor_type.name, n
    np.asarray(d.data)[...] = np.asarray(t.data).reshape(np.asarray(d.data).shape)
r.data.flush()
print(f'wrote {len(S)} tensors into {sys.argv[2]}')
