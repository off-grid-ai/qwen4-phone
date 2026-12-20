#!/usr/bin/env python3
"""Measure candidate engine configurations on a connected phone and keep the fastest safe one.

usage: phone/plan.py devices/<id>.yaml [pack/manifest.json] [options]

The planner answers one question on the actual phone instead of assuming the OnePlus Nord's numbers:
which hot-expert cache size stays fast and safe?  It generates candidates with phone/mkargs.py, runs
the installed engine one-shot with a fixed prompt, measures tokens/sec, swap-ins and available memory,
checks that every candidate produces the same token ids, cools between runs and stops above the thermal
limit.  Lower-hot candidates are fallbacks for a phone whose Android leaves less RAM than the Nord.

This changes no model files and never changes quality settings (NORD_TOPK is whatever the device profile
and manifest select).  It leaves the chat server stopped; start it again with the documented chat.sh
command when you are done.  Exit status: 0 a candidate was verified (and applied unless --no-apply);
1 no safe candidate; 2 bad input/phone/adb error; 3 too hot.
"""
import argparse
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = ROOT / 'phone/prof/p_code1.tok'
DEFAULT_MANIFEST = ROOT / 'pack/manifest.json'
PROMPT_REMOTE = '/data/local/tmp/plan-prompt.tok'
STAGE_REMOTE = '/data/local/tmp/plan-engine.args'
ARGS_REMOTE = '/data/local/tmp/chat/engine.args'
SENSOR_RE = re.compile(r'^/[a-zA-Z0-9._/-]+$')


class PlanError(Exception):
    """Bad input, phone, sensor or adb state (exit 2)."""


class ThermalStop(Exception):
    """The phone is too hot to continue (exit 3)."""


def yaml_field(path, key, optional=False):
    """Read one scalar from the flat probe profile, matching gate/check.sh's strictness."""
    lines = Path(path).read_text().splitlines()
    hits = []
    for line in lines:
        if line.startswith(key + ':'):
            value = line.split('#', 1)[0].strip()[len(key) + 1:].strip()
            hits.append(value)
    if len(hits) != 1:
        raise PlanError(f'missing or duplicate {key} in {path}')
    value = hits[0]
    if not optional and (not value or value.lower() == 'none' or value.startswith('<') or re.search(r'\s', value)):
        raise PlanError(f'missing or invalid {key} in {path}')
    return value


def positive(text, name):
    if not re.fullmatch(r'[0-9]+', str(text)) or int(text) <= 0:
        raise PlanError(f'{name} must be a positive integer')
    return int(text)


def parse_steps(text):
    if not re.fullmatch(r'[0-9]+(?:,[0-9]+)*', text):
        raise PlanError('--hot-steps must be comma-separated positive integers')
    values = [positive(x, '--hot-steps') for x in text.split(',')]
    if len(values) != len(set(values)):
        raise PlanError('--hot-steps must not repeat a value')
    return values


def read_prompt(path):
    try:
        text = Path(path).read_text()
    except OSError as error:
        raise PlanError(f'cannot read prompt file {path}: {error}')
    text = text.strip()
    if not text or not re.fullmatch(r'[0-9]+(?:\s+[0-9]+)*', text):
        raise PlanError(f'prompt file {path} must contain token ids separated by whitespace')
    return text + '\n'


def run_cmd(argv, timeout, cwd=None):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except FileNotFoundError:
        raise PlanError(f'{argv[0]}: command not found')
    except subprocess.TimeoutExpired:
        return None


class Phone:
    def __init__(self, serial):
        self.serial = serial
        self.uid_root = False

    def adb(self, *args, timeout=60):
        return run_cmd(['adb', '-s', self.serial, *args], timeout)

    def shell(self, command, timeout=60):
        return self.adb('shell', command, timeout=timeout)

    def rooted(self, uid):
        self.uid_root = (uid == '0')

    def root(self, command, timeout=60):
        if self.uid_root:
            return self.shell(command, timeout=timeout)
        return self.shell(f'su -c {shlex.quote(command)}', timeout=timeout)

    def checked(self, result, what):
        if result is None:
            raise PlanError(f'{what}: adb timed out')
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip().splitlines()
            detail = detail[-1] if detail else f'exit {result.returncode}'
            raise PlanError(f'{what}: {detail}')
        return result.stdout

    def temp(self, sensor):
        out = self.checked(self.shell(f'cat {sensor}/temp'), f'cannot read skin sensor {sensor}')
        out = out.strip()
        if not re.fullmatch(r'[0-9]+', out) or int(out) <= 0:
            raise PlanError(f'invalid skin sensor reading from {sensor}: {out!r}')
        return int(out)

    def stage(self, content, work):
        local = Path(work) / 'engine.args'
        local.write_text(content)
        self.checked(self.adb('push', str(local), STAGE_REMOTE), 'cannot push candidate engine.args')
        self.checked(self.root(f'cp {STAGE_REMOTE} {ARGS_REMOTE}'), 'cannot install candidate engine.args')
        have = self.checked(self.shell(f'cat {ARGS_REMOTE}'), 'cannot verify candidate engine.args')
        if have != content:
            raise PlanError('phone engine.args did not match the staged configuration')


def mkargs(profile, manifest, *extra):
    cmd = [sys.executable, '-B', str(ROOT / 'phone/mkargs.py'), str(profile), str(manifest), *extra]
    result = run_cmd(cmd, timeout=30)
    if result is None:
        raise PlanError('phone/mkargs.py timed out')
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise PlanError(detail[-1] if detail else 'phone/mkargs.py failed')
    content = result.stdout
    hot = re.search(r'--nvq-hot (\d+)', content)
    ctx = re.search(r'\bCTX=(\d+)', content)
    topk = re.search(r'^export NORD_TOPK=(\d+)', content, re.M)
    if not hot or not ctx or not topk:
        raise PlanError('phone/mkargs.py did not produce a complete engine.args')
    return {'content': content, 'hot': int(hot.group(1)), 'ctx': int(ctx.group(1)),
            'topk': int(topk.group(1))}


def build_candidates(profile, manifest, steps):
    base = mkargs(profile, manifest)
    candidates = [base]
    seen = {base['hot']}
    for step in steps:
        hot = base['hot'] - step
        if hot <= 0 or hot in seen:
            continue
        try:
            candidate = mkargs(profile, manifest, '--hot', str(hot))
        except PlanError:
            continue          # that smaller size cannot satisfy the minimum context; skip it
        if candidate['hot'] in seen:
            continue
        candidates.append(candidate)
        seen.add(hot)
    return candidates


DECODE_RE = re.compile(r'\]\s+(\d+)\s+tok in\s+[0-9.]+s\s*=\s*([0-9.]+)\s+tok/s')
PSWPIN_RE = re.compile(r'\bpswpin\s+(\d+)')
AVAIL_RE = re.compile(r'\bavail\s+(\d+)\s+MB')
TOKENS_RE = re.compile(r'^\s*tokens:\s*([0-9 ]+)\s*$', re.M)


def parse_run(result, min_avail):
    if result is None:
        return False, 'timed out', None
    out = (result.stdout or '') + '\n' + (result.stderr or '')
    if result.returncode != 0:
        return False, f'exit {result.returncode}', None
    decode_line = next((line for line in out.splitlines() if DECODE_RE.search(line)), None)
    decode = DECODE_RE.search(decode_line) if decode_line else None
    # The prompt summary also says pswpin 0; only the decode line describes this run.
    swap = PSWPIN_RE.search(decode_line) if decode_line else None
    avail = AVAIL_RE.search(decode_line) if decode_line else None
    tokline = TOKENS_RE.search(out)
    if not decode:
        return False, 'no decode result', None
    if not swap or not avail or not tokline:
        return False, 'result lacks pswpin/avail/token ids', None
    if int(decode.group(1)) <= 0:
        return False, 'no tokens generated', None
    speed = float(decode.group(2))
    if not math.isfinite(speed) or speed <= 0:
        return False, 'invalid decode speed', None
    pswpin = int(swap.group(1))
    available = int(avail.group(1))
    token_ids = tuple(int(x) for x in tokline.group(1).split())
    run = {'speed': speed, 'pswpin': pswpin, 'avail_mb': available, 'tokens': token_ids}
    if pswpin > 0:
        return False, f'pswpin {pswpin} (phone swapped during decode)', run
    if available < min_avail:
        return False, f'available memory {available} MB is below {min_avail} MB', run
    return True, 'ok', run


def wait_for_cool(phone, sensor, cool_mc, max_mc, timeout_s, poll_s):
    deadline = time.monotonic() + timeout_s
    while True:
        temp = phone.temp(sensor)
        if temp > max_mc:
            raise ThermalStop(f'phone at {temp / 1000:.1f} C, above {max_mc / 1000:.1f} C; let it cool')
        if temp <= cool_mc:
            return temp
        if time.monotonic() >= deadline:
            raise ThermalStop(f'phone still at {temp / 1000:.1f} C after {timeout_s:g}s; let it cool')
        time.sleep(poll_s)


def format_candidate(c):
    return f"hot={c['hot']} ctx={c['ctx']} topk={c['topk']}"


def write_report(path, data):
    if path:
        Path(path).write_text(json.dumps(data, indent=2) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split('\n\n')[0])
    parser.add_argument('profile')
    parser.add_argument('manifest', nargs='?', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--tokens', default='96', help='tokens to decode per run (default 96)')
    parser.add_argument('--reps', default='2', help='repetitions per candidate (default 2)')
    parser.add_argument('--hot-steps', default='16,32', help='hot-expert fallback steps (default 16,32)')
    parser.add_argument('--prompt', default=str(DEFAULT_PROMPT), help='token-id prompt file (default phone/prof/p_code1.tok)')
    parser.add_argument('--min-avail', default='128', help='minimum MemAvailable MB after a run (default 128)')
    parser.add_argument('--cool-temp-c', default='38', help='cool down to this skin temperature C (default 38)')
    parser.add_argument('--max-temp-c', default='46', help='stop above this skin temperature C (default 46)')
    parser.add_argument('--cool-timeout', default='900', help='seconds to wait for cooling (default 900)')
    parser.add_argument('--poll', default='5', help='cooling poll interval seconds (default 5)')
    parser.add_argument('--timeout', default='300', help='seconds allowed for one engine run (default 300)')
    parser.add_argument('--no-apply', action='store_true', help='measure but restore the previous engine.args')
    parser.add_argument('--report', help='write a JSON report to this local path')
    opt = parser.parse_args(argv)

    report = {'profile': str(opt.profile), 'candidates': [], 'winner': None, 'applied': False}
    try:
        tokens = positive(opt.tokens, '--tokens')
        reps = positive(opt.reps, '--reps')
        steps = parse_steps(opt.hot_steps)
        if not re.fullmatch(r'[0-9]+', opt.min_avail):
            raise PlanError('--min-avail must be a non-negative integer')
        min_avail = int(opt.min_avail)
        cool_c = positive(opt.cool_temp_c, '--cool-temp-c')
        max_c = positive(opt.max_temp_c, '--max-temp-c')
        if cool_c > max_c:
            raise PlanError('--cool-temp-c cannot be hotter than --max-temp-c')
        cool_timeout = positive(opt.cool_timeout, '--cool-timeout')
        poll = positive(opt.poll, '--poll')
        timeout = positive(opt.timeout, '--timeout')

        serial = yaml_field(opt.profile, 'adb_serial')
        sensor = yaml_field(opt.profile, 'skin_sensor')
        if not SENSOR_RE.fullmatch(sensor):
            raise PlanError('invalid skin_sensor in profile')
        rootflag = yaml_field(opt.profile, 'root')
        if rootflag.lower() != 'yes':
            raise PlanError('this planner needs a rooted phone (profile root: yes)')
        prompt_text = read_prompt(opt.prompt)
        if not opt.manifest.is_file():
            raise PlanError(f'manifest not found: {opt.manifest}')
        candidates = build_candidates(opt.profile, opt.manifest, steps)
    except PlanError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2

    phone = Phone(serial)
    report.update({'tokens': tokens, 'reps': reps, 'min_avail_mb': min_avail,
                   'cool_temp_c': cool_c, 'max_temp_c': max_c})
    report['candidates'] = [{**{k: c[k] for k in ('hot', 'ctx', 'topk')}, 'runs': [], 'valid': False,
                             'reason': 'not run'} for c in candidates]
    try:
        uid = phone.checked(phone.shell('id -u'), 'cannot run adb shell on the phone').strip()
        if uid != '0':
            uid = phone.checked(phone.root('id -u'), 'root (su) is required but not available').strip()
            if uid != '0':
                raise PlanError('root (su) is required but not available')
        phone.rooted(uid)
        temp0 = phone.temp(sensor)
        report['start_temp_c'] = temp0 / 1000
        original = phone.checked(phone.shell(f'cat {ARGS_REMOTE}'), 'no installed engine.args; run phone/push.sh first')
        if not original.strip():
            raise PlanError('installed engine.args is empty; run phone/push.sh first')
        phone.checked(phone.root('sh /data/local/tmp/chat/chat.sh stop'), 'cannot stop chat server')
        busy = phone.root('pidof nord', timeout=30)
        if busy is None:
            raise PlanError('cannot check for running nord')
        if busy.stdout.strip():
            raise PlanError('engine busy: another nord run is active; stop it first')
        if busy.returncode not in (0, 1):
            raise PlanError('cannot check for running nord')
        phone.checked(phone.adb('push', opt.prompt, PROMPT_REMOTE), 'cannot push the planning prompt')
    except PlanError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2

    work = tempfile.TemporaryDirectory(prefix='nord-plan-')
    try:
        status, message = 0, None
        winner = None
        reference = None
        try:
            for rep in range(reps):
                order = list(range(len(candidates))) if rep % 2 == 0 else list(reversed(range(len(candidates))))
                for ci in order:
                    candidate = candidates[ci]
                    target = report['candidates'][ci]
                    before = wait_for_cool(phone, sensor, cool_c * 1000, max_c * 1000, cool_timeout, poll)
                    phone.stage(candidate['content'], work.name)
                    cmd = f'sh /data/local/tmp/chat/engine.sh {PROMPT_REMOTE} {tokens}'
                    result = phone.root(cmd, timeout=timeout)
                    if result is None:
                        phone.root('pkill -x nord', timeout=15)
                    ok, reason, run = parse_run(result, min_avail)
                    after_mc = phone.temp(sensor)
                    if run is not None:
                        run['temp_before_c'] = before / 1000
                        run['ok'] = ok
                        run['reason'] = reason
                        run['temp_after_c'] = after_mc / 1000
                        target['runs'].append(run)
                        if ok and reference is None:
                            reference = run['tokens']
                    if after_mc > max_c * 1000:
                        raise ThermalStop(f'phone reached {after_mc / 1000:.1f} C, above {max_c} C')
                    target.setdefault('run_errors', []).append(reason)
                    if not ok:
                        print(f"{format_candidate(candidate)} run {rep + 1}: rejected ({reason})")
                    else:
                        print(f"{format_candidate(candidate)} run {rep + 1}: {run['speed']:.2f} tok/s, "
                              f"pswpin {run['pswpin']}, avail {run['avail_mb']} MB, temp {run['temp_after_c']:.1f} C")
            for ci, candidate in enumerate(candidates):
                target = report['candidates'][ci]
                runs = target['runs']
                problems = []
                if len(runs) != reps:
                    problems.append('not all runs completed')
                for reason in target.get('run_errors', []):
                    if reason != 'ok' and reason not in problems:
                        problems.append(reason)
                if reference is not None and runs and any(r['ok'] and r['tokens'] != reference for r in runs):
                    problems.append('generated token ids differ from the first successful run')
                if problems:
                    target['valid'] = False
                    target['reason'] = '; '.join(problems)
                else:
                    speeds = [r['speed'] for r in runs]
                    target['valid'] = bool(speeds)
                    target['reason'] = 'ok' if speeds else 'no runs'
                    if speeds:
                        target['median_tok_s'] = statistics.median(speeds)
            valid = [(i, c) for i, c in enumerate(report['candidates']) if c['valid'] and 'median_tok_s' in c]
            for i, candidate in enumerate(report['candidates']):
                print(f"{format_candidate(candidate)}: "
                      + (f"median {candidate['median_tok_s']:.2f} tok/s" if candidate['valid'] else f"INVALID: {candidate['reason']}"))
            if valid:
                best_i, best = max(valid, key=lambda item: (item[1]['median_tok_s'], -item[0]))
                winner = candidates[best_i]
                report['winner'] = {'hot': winner['hot'], 'ctx': winner['ctx'], 'topk': winner['topk'],
                                    'median_tok_s': report['candidates'][best_i]['median_tok_s']}
                print(f"winner: {format_candidate(winner)} at {report['winner']['median_tok_s']:.2f} tok/s")
            else:
                status = 1
                message = 'no safe candidate: every configuration failed or violated the memory/output checks'
        except ThermalStop as error:
            status = 3
            message = f'STOP: {error}'
        except PlanError as error:
            status = 2
            message = str(error)
        finally:
            apply = bool(winner is not None and status == 0 and not opt.no_apply)
            target_content = winner['content'] if apply else original
            try:
                phone.stage(target_content, work.name)
                if apply:
                    report['applied'] = True
                    report['winner']['applied'] = True
                elif winner is not None:
                    report['winner']['applied'] = False
            except PlanError as error:
                if status == 0:
                    status = 2
                message = (message + '; ' if message else '') + f'could not restore engine.args: {error}'
        if status:
            print(message, file=sys.stderr)
        elif not report['applied']:
            print('measured only (--no-apply): previous engine.args restored')
        else:
            print('engine.args updated on the phone; the chat server is stopped. Start it with:')
            print("  adb shell su -c 'sh /data/local/tmp/chat/chat.sh server'")
        write_report(opt.report, report)
        return status
    finally:
        work.cleanup()


if __name__ == '__main__':
    sys.exit(main())
