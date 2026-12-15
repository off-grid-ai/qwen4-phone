#!/usr/bin/env python3
"""Pack copies of the phone pack (symlinks) for the desktop RAM tiers: 8 experts per token (NORD_TOPK=8) and a fixed
number of hot experts per layer. nordchat sizes hot experts as (RAM - fixed_gb - ctx*bytes_per_token) / slot, so
fixed_gb is set to land exactly on HOT for this machine at CTX.  usage: mkpacks.py CTX HOT [HOT ...]"""
import json, os, sys
SRC = '/data/nord/pack/hf'; OUT = '/data/nord/desk/packs'
ctx = int(sys.argv[1]); man = json.load(open('/home/admin1/qwen4-phone-ogai/pack/manifest.json'))
ram = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 1e9
slot = man['expert_bytes'] * man['layers'] / 1e9; bpt = man['ctx_bytes_per_token'] / 1e9
for hot in map(int, sys.argv[2:]):
    d = f'{OUT}/hot{hot}'; os.makedirs(d, exist_ok=True)
    for f in os.listdir(SRC):
        if f != 'manifest.json' and not f.startswith('.') and not os.path.exists(f'{d}/{f}'): os.symlink(f'{SRC}/{f}', f'{d}/{f}')
    m = dict(man); m['name'] = f'desk-hot{hot}'
    m['fixed_gb'] = ram - ctx * bpt - (hot + 0.5) * slot          # lands on hot (rounded down to a multiple of 8)
    m['env'] = {'NORD_TOPK': '8'}
    json.dump(m, open(f'{d}/manifest.json', 'w'), indent=1)
    print(d, f"fixed_gb={m['fixed_gb']:.3f} -> hot {hot}, hot experts {hot * slot:.2f} GB")
