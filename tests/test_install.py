"""Exercise the installer with an isolated pack and a recording ADB client."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ('nord-r13', 'nordchat', 'vocab.txt', 'merges.txt', 'vocab.json.gz')


class InstallTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ('phone', 'pack', 'devices'):
            shutil.copytree(ROOT / name, self.root / name)
        self.log = self.root / 'calls'
        self.profile = self.root / 'target.yaml'
        self.profile.write_text('id: fixture\nmodel: Test\nram_kb: 11617624\nisa: armv8.2-a+dotprod+fp16\ncores:\n  - [0, 1804800]\n  - [1, 2400000]\nadb_serial: usb-test\nwifi_ip: none\n')
        self.pack = self.root / 'pack with spaces'
        self.pack.mkdir()
        manifest = self.root / 'pack/manifest.json'
        data = json.loads(manifest.read_text())
        for entry in data['sha256']:
            f = self.pack / entry['name']
            f.write_bytes(f.name.encode())
            entry['sha256'] = hashlib.sha256(f.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(data))
        # A failing first adb call stops even the old script before it can write outside this sandbox.
        adb = self.root / 'adb'
        adb.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALLS"\nexit 1\n')
        adb.chmod(0o755)

    def push(self, **env):
        return subprocess.run(['bash', 'phone/push.sh', str(self.profile), str(self.pack)],
                              cwd=self.root, capture_output=True, text=True, timeout=15,
                              env=dict(env, PATH=f'{self.root}:{os.environ["PATH"]}',
                                       TMPDIR=str(self.root), CALLS=str(self.log)))

    def test_missing_runtime_stops_before_adb(self):
        p = self.push()
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(self.log.exists(), 'do not start pushing an incomplete installation')
        self.assertIn('runtime', p.stderr)

    def runtime(self):
        folder = self.pack / 'runtime'
        folder.mkdir()
        with (folder / 'SHA256SUMS').open('w') as sums:
            for name in RUNTIME:
                content = ('test ' + name).encode()
                (folder / name).write_bytes(content)
                print(hashlib.sha256(content).hexdigest(), name, sep='  ', file=sums)
        return folder

    def test_preflight_rejects_corrupt_runtime_and_bad_context(self):
        folder = self.runtime()
        p = self.push(CTX='1')
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(self.log.exists())
        self.assertIn('ctx', p.stderr.lower())
        (folder / 'nordchat').write_bytes(b'corrupt')
        p = self.push()
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse(self.log.exists())
        self.assertIn('nordchat', p.stderr)

    def simulate(self):
        # Only test the installer here. The transfer helper is tested separately.
        (self.root / 'phone/push_chunked.sh').write_text("""#!/bin/sh
set -eu
test "$ADB_SERIAL" = usb-test
test -z "$WIFI_SERIAL"
printf '%s  %s\\n' "$EXPECTED_SHA256" "$1" | sha256sum -c - >/dev/null
printf 'copy %s/%s\\n' "$2" "$(basename "$1")" >> "$CALLS"
if [ "${FAIL_AT:-}" = "$(basename "$1")" ]; then exit 1; fi
""")
        (self.root / 'adb').write_text("""#!/bin/sh
set -eu
test "$1" = -s && test "$2" = usb-test && test "$3" = shell || exit 1
printf '%s\\n' "$4" >> "$CALLS"
case "$4" in
  *'chmod 755 /data/local/tmp/nord/nord-*'*) exit 1;;
esac
""")

    def test_fresh_install(self):
        self.runtime()
        self.simulate()
        p = self.push()
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.log.read_text()
        for name in ['nord-r13', 'tune.sh', 'nordvis-android', 'nvq-rank-chat.bin']:
            self.assertIn('copy /data/local/tmp/nord/' + name, calls)
        for name in ['nordchat', 'vocab.txt', 'merges.txt', 'vocab.json.gz',
                     'engine.sh', 'chat.sh', 'index.html', 'tok.js', 'engine.args']:
            self.assertIn('copy /data/local/tmp/chat/' + name, calls)
        self.assertIn('ln -sf nord-r13 nord', calls)
        self.assertIn('touch /data/local/tmp/chat/serve', calls)
        self.assertIn('CTX=', p.stdout)

    def test_transfer_error_stops_activation(self):
        self.runtime()
        self.simulate()
        p = self.push(FAIL_AT='nordchat')
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('copy /data/local/tmp/chat/nordchat', self.log.read_text())
        self.assertNotIn('touch ', self.log.read_text())

    def test_existing_trusted_runtime_needs_explicit_opt_in(self):
        self.simulate()
        p = self.push(USE_DEVICE_RUNTIME='1')
        self.assertEqual(p.returncode, 0, p.stderr)
        calls = self.log.read_text()
        self.assertIn('test -s /data/local/tmp/chat/merges.txt', calls)
        self.assertNotIn('copy /data/local/tmp/chat/nordchat', calls)
        self.assertIn('touch /data/local/tmp/chat/serve', calls)
