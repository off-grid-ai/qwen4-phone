"""Offline checks for the measured configuration planner with a recording ADB fake."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
NORD = ROOT / 'devices/nord.yaml'
MANIFEST = ROOT / 'pack/manifest.json'

FAKE_ADB = r'''#!/usr/bin/env python3
import os, pathlib, re, shutil, sys
calls = pathlib.Path(os.environ['CALLS'])
device = pathlib.Path(os.environ['DEVICE'])
args = sys.argv[1:]
with calls.open('a') as f:
    f.write(repr(args) + '\n')
if os.environ.get('UNREACHABLE'):
    print('adb: device offline', file=sys.stderr)
    sys.exit(1)
if args[:1] == ['-s']:
    if len(args) < 2 or args[1] != 'test-phone':
        print('wrong serial', file=sys.stderr); sys.exit(2)
    args = args[2:]
if not args:
    sys.exit(2)
if args[0] == 'push':
    if len(args) != 3:
        sys.exit(2)
    src, dst = args[1], args[2]
    if not dst.startswith('/data/local/tmp/'):
        print('bad push destination', file=sys.stderr); sys.exit(2)
    out = device / dst.lstrip('/')
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    sys.exit(0)
if args[0] != 'shell' or len(args) != 2:
    print('unexpected adb invocation', file=sys.stderr); sys.exit(2)
cmd = args[1]
if cmd == 'id -u':
    print(os.environ.get('ADB_UID', '2000')); sys.exit(0)
if cmd == "su -c 'id -u'":
    print(os.environ.get('SU_UID', '0')); sys.exit(0)
if cmd.startswith('cat ') and cmd.endswith('/temp'):
    marker = device / 'ran'
    hot_after = os.environ.get('READING_AFTER_HOT')
    if (marker.exists() and os.environ.get('READING_AFTER_ENGINE')
            and (not hot_after or marker.read_text() == hot_after)):
        print(os.environ['READING_AFTER_ENGINE'])
    else:
        print(os.environ.get('READING', '35000'))
    sys.exit(0)
if cmd == 'cat /data/local/tmp/chat/engine.args':
    p = device / 'data/local/tmp/chat/engine.args'
    if not p.is_file():
        print('No such file', file=sys.stderr); sys.exit(1)
    sys.stdout.write(p.read_text()); sys.exit(0)
if 'chat.sh stop' in cmd:
    sys.exit(0)
if cmd in ('pidof nord', "su -c 'pidof nord'"):
    if os.environ.get('BUSY'):
        print('123'); sys.exit(0)
    sys.exit(1)
if "cp /data/local/tmp/plan-engine.args /data/local/tmp/chat/engine.args" in cmd:
    src = device / 'data/local/tmp/plan-engine.args'
    dst = device / 'data/local/tmp/chat/engine.args'
    if not src.is_file():
        print('no staged args', file=sys.stderr); sys.exit(1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    sys.exit(0)
if 'engine.sh' in cmd:
    cfg = (device / 'data/local/tmp/chat/engine.args').read_text()
    hot = int(re.search(r'--nvq-hot (\d+)', cfg).group(1))
    (device / 'ran').write_text(str(hot))
    base = int(os.environ.get('BASE_HOT', '192'))
    bad = {x for x in os.environ.get('ENGINE_FAIL', '').split(',') if x}
    if str(hot) in bad:
        print('Killed', file=sys.stderr); sys.exit(int(os.environ.get('ENGINE_FAIL_RC', '137')))
    speed = float(os.environ.get('BASE_SPEED', '10.00')) - (base - hot) * float(os.environ.get('SLOW_PER_HOT', '0.02'))
    if str(hot) in {x for x in os.environ.get('SLOW_HOT', '').split(',') if x}:
        speed = float(os.environ['SLOW_SPEED'])
    pswpin = 1 if str(hot) in {x for x in os.environ.get('PSWPIN_HOT', '').split(',') if x} else 0
    avail = int(os.environ.get('BASE_AVAIL', '700')) + (base - hot) * int(os.environ.get('AVAIL_PER_HOT', '8'))
    tokens = ' '.join(str(i) for i in range(1, 5))
    if str(hot) in {x for x in os.environ.get('MISMATCH_HOT', '').split(',') if x}:
        tokens += ' 99'
    print('arena: need 8.00 GB')
    print('prompt 251 tokens prefill 1.00s (251.00 tok/s, batch 64) | majflt 0 pswpin 0 MemAvailable 900 MB')
    print(f'[K=0 mtp=7 ngmin=1 pskip=0.00 pth=0.80] 96 tok in 9.60s = {speed:.2f} tok/s | 20 passes, 4.80 tok/pass | majflt 0 (0.0/tok) pswpin {pswpin} (0.0/tok) avail {avail} MB | cold experts 1.00/tok | Nhist 2:1 dsteps 1 | accepted by depth: 1/1')
    print('    tokens: ' + tokens)
    sys.exit(0)
print('unexpected shell command: ' + cmd, file=sys.stderr)
sys.exit(2)
'''

PROFILE = '''# fixture device
id: fold3
model: SM-F926B
soc: SM8350
root: yes
ram_kb: 11617624
isa: armv8.2-a+dotprod+fp16
adb_serial: test-phone
wifi_ip: 192.0.2.1
skin_sensor: /sys/class/thermal/thermal_zone9
storage_read_mbs: 827
cores:
  - [0, 1804800]
  - [1, 1804800]
  - [2, 1804800]
  - [3, 1804800]
  - [4, 1804800]
  - [5, 1804800]
  - [6, 2208000]
  - [7, 2400000]
'''


class PlanTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = self.root / 'profile.yaml'
        self.profile.write_text(PROFILE)
        self.adb = self.root / 'adb'
        self.adb.write_text(FAKE_ADB)
        self.adb.chmod(0o755)
        self.calls = self.root / 'calls'
        self.device = self.root / 'device'
        chat = self.device / 'data/local/tmp/chat'
        chat.mkdir(parents=True)
        self.original = '# old configuration\nCTX=8192\nMODEL=old.gguf\nARGS="--nvq-hot 192 --ctx 8192"\n'
        (chat / 'engine.args').write_text(self.original)
        self.report = self.root / 'report.json'

    def plan(self, *args, **settings):
        env = dict(os.environ, PATH=f'{self.root}:{os.environ["PATH"]}', CALLS=str(self.calls),
                   DEVICE=str(self.device))
        env.update(settings)
        result = subprocess.run([sys.executable, '-B', ROOT / 'phone/plan.py', self.profile, MANIFEST,
                                 '--report', self.report, *args],
                                capture_output=True, text=True, env=env, timeout=30)
        return result

    def calls_text(self):
        return self.calls.read_text() if self.calls.exists() else ''

    def enginecalls(self):
        return [line for line in self.calls_text().splitlines() if 'engine.sh' in line]

    def device_args(self):
        return (self.device / 'data/local/tmp/chat/engine.args').read_text()

    def report_data(self):
        return json.loads(self.report.read_text())

    def test_happy_path_runs_each_candidate_and_applies_the_fastest(self):
        p = self.plan('--reps', '1', '--hot-steps', '16')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('winner', p.stdout.lower())
        self.assertEqual(len(self.enginecalls()), 2)
        self.assertIn('--nvq-hot 192 ', self.device_args())
        data = self.report_data()
        self.assertEqual([c['hot'] for c in data['candidates']], [192, 176])
        self.assertEqual(data['winner']['hot'], 192)
        self.assertTrue(data['applied'])
        self.assertTrue(data['candidates'][0]['valid'])
        self.assertIn('tok/s', p.stdout)

    def test_falls_back_when_the_default_configuration_swaps(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', PSWPIN_HOT='192')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('--nvq-hot 176 ', self.device_args())
        self.assertNotIn('--nvq-hot 192 ', self.device_args())
        data = self.report_data()
        self.assertFalse(data['candidates'][0]['valid'])
        self.assertIn('pswpin', data['candidates'][0]['reason'])
        self.assertEqual(data['winner']['hot'], 176)
        self.assertTrue(data['applied'])

    def test_all_unsafe_candidates_leave_the_phone_unchanged(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', PSWPIN_HOT='192,176')
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertEqual(self.device_args(), self.original)
        data = self.report_data()
        self.assertIsNone(data['winner'])
        self.assertFalse(data['applied'])
        self.assertIn('no safe candidate', p.stderr.lower())

    def test_output_mismatch_is_rejected(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', MISMATCH_HOT='176')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.report_data()['winner']['hot'], 192)
        self.assertIn('differ', self.report_data()['candidates'][1]['reason'])

    def test_thermal_stop_happens_before_an_engine_run_and_restores_args(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', READING='46001')
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertIn('STOP', p.stdout + p.stderr)
        self.assertEqual(self.enginecalls(), [])
        self.assertEqual(self.device_args(), self.original)
        self.assertFalse(self.report_data()['applied'])

    def test_no_apply_restores_the_original_configuration(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', '--no-apply')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(self.device_args(), self.original)
        self.assertFalse(self.report_data()['applied'])
        self.assertEqual(self.report_data()['winner']['hot'], 192)

    def test_unreachable_phone_fails_without_touching_configuration(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', UNREACHABLE='1')
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertEqual(self.device_args(), self.original)
        self.assertNotIn('engine.sh', self.calls_text())

    def test_missing_root_and_busy_engine_are_input_errors(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', SU_UID='2000', ADB_UID='2000')
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn('root', (p.stdout + p.stderr).lower())
        self.assertEqual(self.enginecalls(), [])
        self.assertEqual(self.device_args(), self.original)
        p = self.plan('--reps', '1', '--hot-steps', '16', BUSY='1')
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn('busy', (p.stdout + p.stderr).lower())
        self.assertEqual(self.enginecalls(), [])

    def test_bad_profile_prompt_or_inputs_stop_before_adb(self):
        self.profile.write_text(PROFILE.replace('skin_sensor: /sys/class/thermal/thermal_zone9\n', ''))
        p = self.plan('--reps', '1', '--hot-steps', '16')
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertEqual(self.calls_text(), '')
        self.profile.write_text(PROFILE)
        for args in (['--tokens', '0'], ['--reps', '0'], ['--hot-steps', '0'], ['--max-temp-c', '30', '--cool-temp-c', '40']):
            with self.subTest(args=args):
                p = self.plan(*args)
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertEqual(self.calls_text(), '')
        p = self.plan('--reps', '1', '--prompt', str(self.root / 'missing.tok'))
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertEqual(self.calls_text(), '')

    def test_a_failed_candidate_is_not_selected(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', ENGINE_FAIL='192', SLOW_HOT='176', SLOW_SPEED='8.5')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        data = self.report_data()
        self.assertFalse(data['candidates'][0]['valid'])
        self.assertEqual(data['winner']['hot'], 176)
        self.assertIn('exit 137', data['candidates'][0]['reason'])

    def test_low_available_memory_is_also_rejected(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', BASE_AVAIL='80', AVAIL_PER_HOT='8')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        data = self.report_data()
        self.assertFalse(data['candidates'][0]['valid'])
        self.assertIn('available memory', data['candidates'][0]['reason'])
        self.assertEqual(data['winner']['hot'], 176)

    def test_heat_after_a_failed_run_stops_and_restores_the_configuration(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', ENGINE_FAIL='192',
                      READING='35000', READING_AFTER_ENGINE='47000')
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertIn('STOP', p.stderr)
        self.assertEqual(self.device_args(), self.original)
        self.assertIsNone(self.report_data()['winner'])

    def test_heat_after_the_last_failed_candidate_still_stops(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', ENGINE_FAIL='176',
                      READING='35000', READING_AFTER_ENGINE='47000', READING_AFTER_HOT='176')
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertIn('STOP', p.stderr)
        self.assertEqual(self.device_args(), self.original)
        self.assertIsNone(self.report_data()['winner'])
        self.assertFalse(self.report_data()['applied'])

    def test_will_not_start_when_the_phone_does_not_cool_down(self):
        p = self.plan('--reps', '1', '--hot-steps', '16', '--poll', '1', '--cool-timeout', '1', READING='40000')
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertEqual(self.enginecalls(), [])
        self.assertEqual(self.device_args(), self.original)

    def test_repetitions_are_recorded_for_each_candidate(self):
        p = self.plan('--reps', '2', '--hot-steps', '16')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(len(self.enginecalls()), 4)
        data = self.report_data()
        self.assertEqual([len(c['runs']) for c in data['candidates']], [2, 2])
        self.assertIn('median_tok_s', data['candidates'][0])
        self.assertEqual(data['winner']['hot'], 192)

    def test_invalid_min_avail_and_duplicate_steps_are_input_errors(self):
        for args in (['--min-avail', '-1'], ['--min-avail', 'x'], ['--hot-steps', '16,16']):
            with self.subTest(args=args):
                p = self.plan(*args)
                self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                self.assertEqual(self.calls_text(), '')


if __name__ == '__main__':
    unittest.main()
