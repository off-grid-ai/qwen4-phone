# Measure the best configuration on your phone

`phone/plan.py` tests candidate engine configurations on the connected phone, picks the fastest one
that stays within memory and thermal limits, and writes the winning `engine.args` back to the phone.
It replaces guessing from another phone's numbers with measurements from this phone.

This is most useful on a phone that differs from the OnePlus Nord used to calibrate the pack — for
example a Galaxy Z Fold3. The Nord's manifest `fixed_gb` was measured with OxygenOS/LineageOS memory
use; Samsung One UI can leave less free RAM even with the same 12 GB total. Lower-hot fallbacks give
the planner somewhere safe to go if the Nord-sized cache swaps or runs out of memory.

## Before you start

- The phone is rooted and `probe/probe.sh` has written its profile with `root: yes`.
- The runtime and model pack are already installed by `phone/push.sh`.
- You have run `adb shell su -c 'sh /data/local/tmp/nord/tune.sh'`.
- Close other apps. The planner stops `nordchat` while it measures and leaves it stopped afterwards.

On a Galaxy Z Fold3, check the exact model's bootloader unlock/root route first. US carrier models may
be locked; rooting Samsung phones trips Knox and can break Samsung Pay, Secure Folder and similar
services. The planner only changes the phone's `engine.args`; it does not root the phone.

## Run it

```bash
phone/plan.py devices/<your-phone>.yaml --report plan-report.json
```

The defaults are deliberately conservative:

| Setting | Default | Meaning |
|---|---:|---|
| `--tokens` | 96 | tokens decoded per run |
| `--reps` | 2 | runs per candidate, alternating order to reduce drift |
| `--hot-steps` | 16,32 | lower-hot fallbacks tried below the profile's normal target |
| `--prompt` | `phone/prof/p_code1.tok` | token-id code prompt used for the measurement |
| `--min-avail` | 128 | reject a run with less MemAvailable than this after decoding (MB) |
| `--cool-temp-c` | 38 | wait for the skin sensor to fall to this temperature before each run |
| `--max-temp-c` | 46 | stop if the phone reaches this temperature |
| `--cool-timeout` | 900 | seconds to wait for cooling before stopping |
| `--poll` | 5 | seconds between temperature checks while cooling |
| `--timeout` | 300 | seconds allowed for one engine run |
| `--no-apply` | off | measure and report, then restore the previous `engine.args` |

Useful variations:

```bash
# See the measurements without changing the phone's configuration
phone/plan.py devices/<your-phone>.yaml --no-apply --report plan-report.json

# A longer sustained sample (takes longer and heats more)
phone/plan.py devices/<your-phone>.yaml --tokens 160 --reps 3 --report plan-report.json
```

The planner stops the chat server, checks for any other `nord` process, and refuses to continue if
one is active. It cools between runs. If the phone reaches `--max-temp-c`, it stops and restores the
previous configuration.

## What it does on each candidate

1. `phone/mkargs.py` builds the profile's normal configuration (the base candidate).
2. It also tries lower hot-cache sizes from `--hot-steps` when they still fit with the minimum
   context. These are fallbacks for a phone whose Android uses more RAM than the Nord. Fewer hot
   experts means more cold-expert flash reads and generally lower speed, but more memory headroom.
3. Each candidate is pushed to `/data/local/tmp/chat/engine.args` and run one-shot through
   `phone/chat/engine.sh` with the token prompt.
4. From the engine's decode line it records tokens/sec, `pswpin` (swap-ins), `MemAvailable`, cold
   experts and temperature. A candidate is rejected if:
   - the engine exits unsuccessfully or times out;
   - it swaps (`pswpin > 0`);
   - available memory after decoding is below `--min-avail`;
   - the generated token ids differ from the first successful run.

   Hot-cache size and context budget must not change the generated tokens; a mismatch means
   something is wrong, not a faster configuration.
5. The fastest valid candidate by median tokens/sec is installed. Ties prefer the base
   configuration. `--no-apply` restores the original file instead.
6. The chat server is left stopped. Start it when you are ready:
   ```bash
   adb shell su -c 'sh /data/local/tmp/chat/chat.sh server'
   ```

The planner never changes `NORD_TOPK`; it keeps the quality setting from the profile and manifest.
It is not a quality benchmark: run `gate/check.sh` after applying a configuration.

## Fold3 notes

- 12 GB total RAM is the same class as the tested Nord, so the planner may still choose 192 hot
  experts if Samsung's memory use leaves enough room. If it sees swapping or low `MemAvailable`, it
  should fall back to 176 or 160 hot experts automatically.
- Snapdragon 888 has four performance cores; `mkargs.py` selects cores from the probe's frequency
  table. A Fold3 profile should be produced by running `probe/probe.sh` on the phone, not copied from
  the Nord.
- UFS 3.1 is faster than the Nord's storage, but the planner measures the installed pack and
  configuration, not a synthetic benchmark.
- Check hugepages from the probe (`/proc/meminfo` `HugePages_Total`). If the vendor kernel exposes
  no 1 GB pages, the engine falls back to normal memory; run `gate/check.sh` and compare speed before
  assuming the Nord numbers apply.
- The runs are short (96 tokens plus model load). For sustained heat behavior, follow the planner
  with a longer `gate/check.sh` or `phone/prof/prof.sh` session; the planner's thermal checks are a
  guardrail, not a stress test.

## Reading the report

`--report PATH` writes JSON containing each candidate's `hot`, `ctx`, `topk`, per-run speed,
`pswpin`, `avail_mb`, temperatures, validity and rejection reason, plus the winner and whether it
was applied. Example:

```json
{
  "winner": {"hot": 176, "ctx": 35840, "topk": 8, "median_tok_s": 9.68, "applied": true},
  "candidates": [
    {"hot": 192, "ctx": 16384, "valid": false, "reason": "pswpin 1 (phone swapped during decode)"},
    {"hot": 176, "ctx": 35840, "valid": true, "median_tok_s": 9.68}
  ]
}
```

Exit status: **0** a candidate passed and was applied (or measured with `--no-apply`); **1** no safe
candidate; **2** bad input, profile, adb or phone state; **3** too hot or did not cool in time.
