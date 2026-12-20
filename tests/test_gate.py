"""Offline checks: run a disposable copy, never the project's gate/out-check."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


GATE = Path(__file__).resolve().parents[1] / 'gate'
PROMPTS = 'code1 g1 g3 g5 g7 g13 t1 t3'.split()
PROFILE = 'adb_serial: test-phone\nwifi_ip: 192.0.2.1\nskin_sensor: /sys/class/thermal/thermal_zone9\n'


class GateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        gate = self.root / 'gate'
        shutil.copytree(GATE / 'rl', gate / 'rl')
        shutil.copy2(GATE / 'check.sh', gate)
        self.profile = self.root / 'phone.yaml'
        self.profile.write_text(PROFILE)
        self.golden = self.root / 'external answers'
        self.golden.mkdir()
        for p in PROMPTS:
            (self.golden / f'{p}.txt').write_text(f'test answer for {p}')
        self.calls = self.root / 'calls'
        self.fake('adb', r'''
            echo adb >> "$CALLS"
            printf '%s\r\n' "${READING-35000}"
            exit "${ADB_STATUS:-0}"
        ''')
        self.fake('curl', r'''
            for arg do
                case "$arg" in
                    @*.json) p=${arg##*/} ;;
                    --fail|-*f*) fail=1 ;;
                esac
            done
            p=${p%.json}
            echo "$p" >> "$CALLS"
            if [ "$p" = "${HTTP_ERROR-}" ] && [ "${fail-}" = 1 ]; then exit 22; fi
            if [ "$p" = "${TIMEOUT-}" ]; then exit 28; fi
            if [ "$p" = "${OVERRIDE-}" ]; then printf '%s' "$RESPONSE"; exit 0; fi
            printf '{"choices":[{"message":{"content":"test answer for %s"}}],"timings":{"predicted_per_second":5.25}}' "$p"
        ''')

    def fake(self, name, script):
        path = self.root / name
        path.write_text('#!/bin/sh\nset -eu\n' + script + '\n')
        path.chmod(0o755)

    def check(self, status, **settings):
        self.calls.write_text('')
        env = dict(PATH=f"{self.root}:{os.environ['PATH']}", TMPDIR=str(self.root),
                   GOLDEN_DIR=str(self.golden), CALLS=str(self.calls))
        env.update(settings)
        result = subprocess.run(['gate/check.sh', 'phone.yaml'], cwd=self.root, env=env,
                                text=True, capture_output=True, timeout=10)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, status, output)
        if status:
            self.assertNotIn('PASS:', output)
        return output

    def test_requires_all_references_before_contacting_phone(self):
        (self.golden / 'g13.txt').write_text('')
        (self.golden / 't3.txt').unlink()
        output = self.check(2)
        self.assertIn('g13.txt', output)
        self.assertIn('t3.txt', output)
        self.assertEqual(self.calls.read_text(), '')

    def test_unwritable_output_is_an_input_error(self):
        (self.root / 'gate/out-check').write_text('not a directory')
        output = self.check(2)
        self.assertIn('cannot create', output)
        self.assertEqual(self.calls.read_text(), '')

    def test_one_mismatch_fails_even_if_later_answers_match(self):
        (self.golden / 'code1.txt').write_text('test answer for code1\n')
        output = self.check(1)
        self.assertIn('DIFFERENT from release', output)
        self.assertEqual(output.count('same as release'), 7)
        self.assertIn('FAIL: answers differ', output)
        self.assertIn(str(self.golden), output)
        self.assertTrue((self.root / 'gate/out-check/code1.json').is_file())

    def test_invalid_profile_stops_before_adb_or_curl(self):
        for line in PROFILE.splitlines(keepends=True):
            field = line.split(':')[0]
            for replacement in ('', f'{field}: none\n', f'{field}: \n', line + line):
                with self.subTest(field=field, replacement=replacement):
                    self.profile.write_text(PROFILE.replace(line, replacement))
                    self.assertIn(field, self.check(2))
                    self.assertEqual(self.calls.read_text(), '')

    def test_checks_temperature_before_warmup_and_every_prompt(self):
        self.golden.rename(self.root / 'gate/golden')
        output = self.check(0, GOLDEN_DIR='', READING='46000')
        self.assertIn('PASS: answers match the release', output)
        self.assertEqual(output.count('5.25 tok/s  same as release'), 8)
        expected = [step for p in ['hi', *PROMPTS] for step in ['adb', p]]
        self.assertEqual(self.calls.read_text().splitlines(), expected)

    def test_overheated_before_warmup(self):
        self.assertIn('STOP:', self.check(3, READING='46001'))
        self.assertEqual(self.calls.read_text().splitlines(), ['adb'])

    def test_sensor_must_return_one_reading_and_exit_successfully(self):
        for reading in ('', '0', 'zone9: permission denied', '35.5', '-1', '35000\n37000', '35 000'):
            with self.subTest(reading=reading):
                self.assertIn('sensor', self.check(2, READING=reading))
                self.assertEqual(self.calls.read_text().splitlines(), ['adb'])
        self.assertIn('sensor', self.check(2, ADB_STATUS='1'))
        self.assertEqual(self.calls.read_text().splitlines(), ['adb'])

    def test_gets_hot_mid_run(self):
        self.fake('adb', '''
            echo adb >> "$CALLS"
            if grep -qx code1 "$CALLS"; then echo 47000; else echo 35000; fi
        ''')
        self.assertIn('STOP:', self.check(3))
        self.assertEqual(self.calls.read_text().splitlines(), ['adb', 'hi', 'adb', 'code1', 'adb'])

    def test_http_and_transport_errors_abort_the_run(self):
        for error in ('HTTP_ERROR', 'TIMEOUT'):
            for p in ('hi', 'g1'):
                with self.subTest(error=error, prompt=p):
                    self.assertIn(p, self.check(2, **{error: p}))
                    self.assertEqual(self.calls.read_text().splitlines()[-1], p)

    def test_bad_json_or_missing_fields_are_not_answer_mismatches(self):
        for p in ('hi', 'code1'):
            for body in ('{', '{"error":"busy"}', '{"choices":[]}',
                         '{"choices":[{"message":{"content":null}}],"timings":{"predicted_per_second":1}}'):
                with self.subTest(prompt=p, body=body):
                    output = self.check(2, OVERRIDE=p, RESPONSE=body)
                    self.assertIn(p, output)
                    self.assertNotIn('Traceback', output)
                    self.assertEqual(self.calls.read_text().splitlines()[-1], p)

    def test_invalid_timing_fails_even_during_warmup(self):
        for p in ('hi', 'code1', 't3'):
            for speed in ('null', '0', '-1', '"5"', 'true', 'NaN', 'Infinity', '{}', '1' + '0' * 400):
                with self.subTest(prompt=p, speed=speed):
                    body = ('{"choices":[{"message":{"content":"test answer for %s"}}],'
                            '"timings":{"predicted_per_second":%s}}' % (p, speed))
                    output = self.check(2, OVERRIDE=p, RESPONSE=body)
                    self.assertIn(p, output)
                    self.assertIn('predicted_per_second', output)
                    self.assertNotIn('Traceback', output)
                    self.assertNotIn('DIFFERENT from release', output)
                    self.assertEqual(self.calls.read_text().splitlines()[-1], p)