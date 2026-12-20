#!/usr/bin/env python3
"""Write the phone's engine.args from its device profile and the model pack manifest.
usage: phone/mkargs.py devices/<id>.yaml [pack/manifest.json] [--ctx N] [--hot N] [--topk 4|8] > engine.args

What depends on the phone, and how it is chosen:
- RAM left after the fixed part of the pack and Android (fixed_gb, measured on the OnePlus Nord) is split between hot
  experts and context:
  - hot experts kept in RAM (--nvq-hot): up to hot_target per layer (192, what the Nord's ~12 tok/s on code needs).
    The rest are read from flash when the router picks them, so fewer hot experts cost speed, not quality.
  - context (--ctx, CTX): every byte left after the hot experts, at ctx_bytes_per_token, up to the model's ctx_max
    (Qwen4: 1M tokens), at least ctx_min. A full conversation touches all of it, so it is budgeted in full.
  --ctx N picks the context instead and gives the hot experts what is left: a longer context costs speed, a shorter
  one buys it back. --hot N fixes the cache size instead of sizing it automatically.
- cores (--cpus): fastest cluster first, then the slow cluster; the two highest-numbered slow cores stay free for the
  phone's UI (on the Nord that is 7,6,0,1,2,3) and join only the prompt prefill (NORD_PREFILL_CPUS, 4,5 on the Nord).
  --cpus LIST overrides that selection (Linux CPU numbers, up to 64 distinct cores; no prefill extras).
"""
import argparse, json, re, sys
from pathlib import Path

def yaml_min(path):   # the profile is flat key: value plus a 'cores' list; no yaml dependency
    d, cores = {}, []
    for line in open(path):
        line = line.split('#', 1)[0].strip()
        if line.startswith('-'):
            m = re.fullmatch(r'-\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]', line)
            if not m:
                sys.exit('invalid cores entry; expected - [id, max_khz]')
            core, freq = int(m.group(1)), int(m.group(2))
            if core >= 64 or any(c == core for c, _ in cores):
                sys.exit('core id must be distinct and between 0 and 63')
            if not freq:
                sys.exit('core max_khz must be positive for auto CPU selection')
            cores.append((core, freq)); continue
        m = re.match(r'([a-z_]+):\s*(.*)$', line)
        if m: d[m.group(1)] = m.group(2).strip()
    if not cores:
        sys.exit('profile has no valid cores entries')
    d['cores'] = cores
    return d

def positive(name, value):
    if not re.fullmatch(r'[0-9]+', str(value)) or int(value) <= 0:
        sys.exit(f'{name} must be a positive integer')
    return int(value)

def sizes(man, ram, ctx, hot):
    # Work in bytes so exact fits don't round down by a cache or context step.
    budget = ram - round(man['fixed_gb'] * 1_000_000_000)
    slot = man['expert_bytes'] * man['layers']  # one more hot expert in every layer
    bpt = man['ctx_bytes_per_token']
    cmin, cmax = man['ctx_min'], man['ctx_max']
    if ctx is not None:
        ctx = positive('--ctx', ctx)
        if not cmin <= ctx <= cmax:
            sys.exit(f'--ctx {ctx}: pick {cmin} to {cmax} tokens')
    if hot is None:
        # With a requested context fill the remaining RAM, otherwise aim for hot_target.
        hot = min(man['experts'], (budget - (ctx or cmin) * bpt) // slot // 8 * 8)
        if ctx is None:
            hot = min(hot, positive('hot_target', man['hot_target']))
    else:
        hot = positive('--hot', hot)
        if hot > man['experts']:
            sys.exit(f"--hot cannot exceed {man['experts']} experts per layer")
    if ctx is None:
        ctx = max(cmin, min(cmax, (budget - hot * slot) // bpt // 1024 * 1024))
    # --nvq-hot 0 disables ranking and loads every expert.
    if hot <= 0 or hot * slot + ctx * bpt > budget:
        sys.exit('not enough RAM for context and a positive hot cache; reduce --ctx or --hot')
    return ctx, hot

def cpus_arg(value, known):
    if not re.fullmatch(r'[0-9]+(?:,[0-9]+)*', value):
        sys.exit('--cpus: core list must be comma-separated CPU numbers')
    nums = [int(c) for c in value.split(',')]
    if len(nums) > 64 or any(n >= 64 for n in nums) or len(set(nums)) != len(nums):
        sys.exit('--cpus: core ids must be distinct and between 0 and 63')
    if any(n not in known for n in nums):
        sys.exit('--cpus: core id not present in the device profile')
    return ','.join(map(str, nums))

def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('profile')
    parser.add_argument('manifest', type=Path, nargs='?', default=Path(__file__).resolve().parents[1] / 'pack/manifest.json')
    parser.add_argument('--ctx', help='tokens of context')
    parser.add_argument('--hot', help='hot experts kept in RAM per layer')
    parser.add_argument('--cpus', help='comma-separated CPU numbers')
    parser.add_argument('--topk', choices=('4', '8'), help='experts routed per token')
    opt = parser.parse_args()
    prof = yaml_min(opt.profile)
    man = json.loads(opt.manifest.read_text())
    env = man.get('env', {})
    topk = opt.topk or str(prof.get('topk', env.get('NORD_TOPK', 8)))
    if topk not in ('4', '8'):
        parser.error('topk must be 4 or 8')
    env['NORD_TOPK'] = topk
    if 'dotprod' not in prof.get('isa', ''):
        sys.exit(f"{prof.get('soc')} has no ARMv8.2 dot-product instructions; the engine's kernels need them (see AGENTS.md, older phones)")
    ram = positive('ram_kb', prof['ram_kb']) * 1024
    ram_gb = ram / 1e9
    if ram_gb < man['min_ram_gb']:
        sys.exit(f"{ram_gb:.1f} GB RAM: below the {man['min_ram_gb']} GB the dense part and Android need")
    ctx = opt.ctx if opt.ctx is not None else prof.get('ctx', man.get('ctx'))
    hot = opt.hot if opt.hot is not None else prof.get('hot_target')
    ctx, hot = sizes(man, ram, ctx, hot)
    ctx_gb = ctx * man['ctx_bytes_per_token'] / 1e9

    cores = sorted(prof['cores'], key=lambda c: (-c[1], c[0]))
    slow = min(f for _, f in cores)
    fast = [c for c, f in cores if f > slow]
    little = sorted(c for c, f in cores if f == slow)
    ui = little[-2:] if len(cores) >= 8 else []
    if opt.cpus is not None:
        cpus, ui = cpus_arg(opt.cpus, {c for c, _ in cores}), []
    else:
        if ui: little = little[:-2]                                 # leave two little cores to the UI while it decodes
        cpus = ','.join(str(c) for c in fast + little)

    P = man['files']
    args = (f"--experts {P['experts']} --nvq-rank {P['rank']} --nvq-hot {hot} "
            f"--mtp {P['mtp']} --mtp-experts {P['mtp_experts']} --dense {','.join(P['dense'])} "
            f"--vocab {P['draft_vocab']} --cpus {cpus} --batch 64 --ctx {ctx} --stop {man['stop_token']}")
    print(f"# written by phone/mkargs.py for {prof.get('id')} ({prof.get('model')}), pack {man['name']}")
    print(f"# {ram_gb:.1f} GB RAM -> {hot} of {man['experts']} experts per layer in RAM, the rest read from flash"
          f" ({prof.get('storage_read_mbs', '?')} MB/s); cores {cpus}")
    print(f"# context {ctx} tokens ({ctx_gb:.2f} GB at full length); phone/mkargs.py --ctx N trades hot experts for context")
    print(f"CTX={ctx}")
    print(f"MODEL={P['trunk']}")
    print(f'ARGS="{args}"')
    print(f'SWEEP="{man["draft"]}"   # drafting K:mtp_chain:ngram_min:pskip:pth (manifest draft)')
    print(f"ln -sf {man['engine']} nord")
    for k, v in env.items():
        print(f"export {k}={v}")
    if ui:   # the UI's two little cores join the prompt prefill only (the UI is idle while a prompt is read)
        print(f"export NORD_PREFILL_CPUS={','.join(map(str, ui))}")
    print("export NORD_CACHE_LIVE=1   # reuse the previous reply's state when the next request extends it")

main()
