#!/usr/bin/env python3
"""Expected expert bytes read from flash per token (8 experts per token, the phone's rank file decides which are hot).

Traffic per (layer, expert) comes from a capture (ids of the top-8 experts per token). For hot count H, an expert pick is
a flash read when the expert is outside the top-H of the rank file. bytes/token = sum over layers of
  8 * sum_e P_L(e) * [e not hot] * (gate + up + down blob bytes of e's format)
(an upper bound: repeated picks within a decode step or the page cache can save reads).
usage: flash_bytes.py (--mix SPEC | --plan PLAN.json [--buckets ..]) [--cap DIR] [--tokens N] [--hot 0,16,64,192]
"""
import sys, json, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--mix'); ap.add_argument('--plan'); ap.add_argument('--buckets', default='32,32,64,64,64')
ap.add_argument('--cap', default='/data/nord/quant/cap/teacher'); ap.add_argument('--tokens', type=int, default=65536)
ap.add_argument('--rank', default='/data/nord/quant/nvq-rank-chat.bin'); ap.add_argument('--hot', default='0,16,64,192')
a = ap.parse_args()
SH = {'gate': (512, 2048), 'up': (512, 2048), 'down': (2048, 512)}


def blob(f, M, K):
    if f in ('base', 'd2k4'): return 512 + M * (2 + K // 64 + K // 4)
    d, k = int(f[1:f.index('k')]), int(f[f.index('k') + 1:])
    return 16 * 2 ** k * d + M * (2 + K // 64 + K * k // d // 8)


rk = np.fromfile(a.rank, np.int32); rank = rk[2:].reshape(rk[0], rk[1])
plan = json.load(open(a.plan))['plan'] if a.plan else None
BK = [int(x) for x in a.buckets.split(',')]
res = {}
for H in [int(x) for x in a.hot.split(',')]:
    tot = 0.0
    for L in range(40):
        ids = np.fromfile(f'{a.cap}/L{L:02d}.ids', np.int32, count=a.tokens * 8)
        P = np.bincount(ids, minlength=256) / (len(ids) / 8)          # picks per token per expert (sums to 8)
        eb = np.zeros(256)
        if plan:
            st = 0
            for b, n in enumerate(BK):
                for e in rank[L][st:st + n]:
                    eb[e] = blob(plan[str(L)][str(b)]['gu'], *SH['gate']) + blob(plan[str(L)][str(b)]['gu'], *SH['up']) + blob(plan[str(L)][str(b)]['dn'], *SH['down'])
                st += n
        else:
            st = 0
            for part in a.mix.split(','):
                n, f = part.split(':'); n = int(n)
                for e in rank[L][st:st + n]: eb[e] = sum(blob(f, *SH[t]) for t in SH)
                st += n
        cold = np.ones(256, bool); cold[rank[L][:H]] = False
        tot += float((P * eb * cold).sum())
    res[H] = round(tot / 1e6, 2)
print(json.dumps(dict(spec=a.mix or a.plan, MB_per_token_by_hot=res)))
