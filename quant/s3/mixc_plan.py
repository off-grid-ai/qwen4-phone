#!/usr/bin/env python3
"""mixC step 3: pick one format per (layer, bucket, role) cell - exact multiple-choice knapsack over the hot-set bytes.

Loss of a cell = lambda[layer] * err (err from mixc_sens.py; lambda from mixc_probe: whole-model KL per unit MoE error at
that layer, so cells from different layers are comparable). Hot buckets (all but the last) share the byte budget
(--budget, default today's 192-expert hot set, 6,476,..., bytes); the cold bucket takes its lowest-loss format (flash only).
Writes the plan JSON that mix_build.py --plan reads: {"L": {"b": {"gu": fmt, "dn": fmt}}, ...} plus the predicted loss.
usage: mixc_plan.py SENS.jsonl [--lam LAM.json] [--budget BYTES] --out PLAN.json
"""
import json, math, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('sens'); ap.add_argument('--lam'); ap.add_argument('--budget', type=float, default=0)
ap.add_argument('--cold-fmt', default='base', help="format for the flash-only bucket ('best' = lowest loss, any size)")
ap.add_argument('--cells', type=int, default=200000); ap.add_argument('--out', required=True)
a = ap.parse_args()

recs = [json.loads(l) for l in open(a.sens)]
lam = {int(k): v for k, v in json.load(open(a.lam)).items()} if a.lam else {}
if lam:   # probed layers only: interpolate the rest linearly (clamped at the ends)
    ks = sorted(lam); lam = {L: float(np.interp(L, ks, [max(lam[k], 0.0) for k in ks])) for L in range(40)}
cold = max(r['bucket'] for r in recs)
items = {}
for r in recs:
    items.setdefault((r['layer'], r['bucket'], r['role']), {})[r['fmt']] = (r['bytes'], lam.get(r['layer'], 1.0) * r['err'])
keys = sorted(items)
base_hot = sum(v['base'][0] for k, v in items.items() if k[1] != cold)
budget = a.budget or base_hot

hot = [k for k in keys if k[1] != cold]
groups = [sorted(items[k].items()) for k in hot]
lo = [min(c for _, (c, _) in g) for g in groups]
room = budget - sum(lo)
assert room >= 0, 'budget below the cheapest plan'
unit = room / a.cells
steps = [[int(math.ceil((c - m) / unit - 1e-9)) for _, (c, _) in g] for g, m in zip(groups, lo)]
dp = np.zeros(a.cells + 1); pick = np.zeros((len(groups), a.cells + 1), dtype=np.int8)
for i, g in enumerate(groups):
    new = np.full(a.cells + 1, np.inf); arg = np.zeros(a.cells + 1, dtype=np.int8)
    for o, ((_, (_, v)), s) in enumerate(zip(g, steps[i])):
        if s > a.cells: continue
        cand = np.full(a.cells + 1, np.inf); cand[s:] = dp[: a.cells + 1 - s] + v
        better = cand < new; new[better], arg[better] = cand[better], o
    dp, pick[i] = new, arg
c = a.cells; choice = {}
for i in range(len(groups) - 1, -1, -1):
    o = int(pick[i, c]); choice[hot[i]] = groups[i][o][0]; c -= steps[i][o]
for k in keys:
    if k[1] == cold: choice[k] = min(items[k], key=lambda f: items[k][f][1]) if a.cold_fmt == 'best' else a.cold_fmt

plan = {}
for (L, b, role), f in choice.items(): plan.setdefault(str(L), {}).setdefault(str(b), {})[role] = f
used = sum(items[k][choice[k]][0] for k in hot)
loss = sum(items[k][choice[k]][1] for k in keys); loss_base = sum(items[k]['base'][1] for k in keys)
cnt = {}
for k in hot: cnt[choice[k]] = cnt.get(choice[k], 0) + 1
summary = dict(hot_bytes=used, budget=budget, hot_vs_base=round(used / base_hot, 4), loss=loss, loss_all_base=loss_base,
               loss_vs_base=round(loss / loss_base, 4), hot_cells_by_fmt=cnt)
json.dump(dict(plan=plan, summary=summary), open(a.out, 'w'), indent=1)
print(json.dumps(summary))
