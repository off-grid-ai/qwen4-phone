#!/usr/bin/env python3
"""Replay real SAM web_use calls (from rl/rounds/q0 tap logs: planner/actor/evaluator, text only for now) against an
OpenAI endpoint and time each: prompt tokens, prefill s, decode tok/s, wall s. Same calls every run (seeded pick).
Calls are taken as consecutive steps of real jobs, so the prompt cache sees what it would see in a run.
usage: sam_step.py PORT [N_JOBS=2] [OUT.json]"""
import json, glob, random, sys, time, urllib.request
PORT = sys.argv[1]; NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 2; OUT = sys.argv[3] if len(sys.argv) > 3 else None
MAXT = {'planner': 400, 'actor': 96, 'evaluator': 160}
files = sorted(glob.glob('/home/admin1/ogad-action/rl/rounds/q0/*/g1/tap/calls.jsonl'))
random.Random(1215).shuffle(files)
res = []
for f in files[:NJ]:
    calls = [json.loads(l) for l in open(f)][:12]          # first 12 calls of the job: plan + ~5 actor/evaluator steps
    for d in calls:
        msgs = [{'role': 'system', 'content': d.get('system', '')}] + \
               [{'role': m['role'], 'content': m['content'] if isinstance(m['content'], str) else
                 ' '.join(p.get('text', '') for p in m['content'] if isinstance(p, dict))} for m in d['messages'][:-1]]
        body = dict(messages=msgs, temperature=0, max_tokens=MAXT.get(d['role'], 128), chat_template_kwargs={'enable_thinking': False})
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=3600)); wall = time.time() - t0
        t = r.get('timings', {}); u = r.get('usage', {})
        row = dict(job=f.split('/')[-4], role=d['role'], prompt=u.get('prompt_tokens', t.get('prompt_n')), out=u.get('completion_tokens', t.get('predicted_n')),
                   cached=t.get('prompt_cache_n', t.get('cache_n')), prefill_s=round(t.get('prompt_ms', 0) / 1000, 2), prefill_tps=round((t.get('prompt_n') or 0) / max(t.get('prompt_ms', 0) / 1000, 1e-6), 1) if t.get('prompt_ms') else t.get('prompt_per_second'), image_ms=t.get('image_encode_ms'),
                   decode_tps=t.get('predicted_per_second'), wall=round(wall, 2), text=r['choices'][0]['message'].get('content', '')[:200])
        res.append(row); print(json.dumps(row), flush=True)
pt = sum(r['prompt'] or 0 for r in res); wt = sum(r['wall'] for r in res)
summ = dict(calls=len(res), prompt_tokens=pt, wall_s=round(wt, 1), s_per_call=round(wt / len(res), 1),
            s_per_step_actor_plus_eval=round(sum(r['wall'] for r in res if r['role'] in ('actor', 'evaluator')) / max(1, sum(r['role'] == 'actor' for r in res)), 1),
            est_min_per_job_28_calls=round(wt / len(res) * 28 / 60, 1))
print('SUMMARY', json.dumps(summ))
if OUT: json.dump(dict(summary=summ, calls=res), open(OUT, 'w'), indent=1)
