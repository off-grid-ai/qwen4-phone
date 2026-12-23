#!/usr/bin/env python3
"""Count answers that hit the length cap and, of those, repetition loops: an answer is a loop if finish == "length" and
its last 60 characters occur 3 or more times (non-overlapping, str.count) in its last 1,500 characters. This reproduces
the published BENCHMARKS.md counts exactly: q8-k8 0, phone-k8 7, q8-k4 13, phone-k4 87 over 1,462 answers.
usage: loops.py NAME [NAME ...]   (reads bench/results/NAME/{ifeval,gsm8k,humaneval,mbpp}.jsonl)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))


def is_loop(s):
    return len(s) >= 60 and s[-1500:].count(s[-60:]) >= 3


for name in sys.argv[1:]:
    cap = loops = total = 0; per = {}
    for task in ('ifeval', 'gsm8k', 'humaneval', 'mbpp'):
        f = f'{HERE}/results/{name}/{task}.jsonl'
        if not os.path.exists(f): continue
        rows = [json.loads(l) for l in open(f)]
        c = [r for r in rows if r.get('finish') == 'length']
        lp = sum(is_loop(r.get('output') or '') for r in c)
        per[task] = (len(rows), len(c), lp); total += len(rows); cap += len(c); loops += lp
    print(f'{name}: answers {total}, length cap {cap}, loops {loops}  ' + ' '.join(f'{k}={v}' for k, v in per.items()))
