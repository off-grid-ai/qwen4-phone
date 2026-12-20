"""Run the real host script and remote shell commands without a phone."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PUSH = ROOT / 'phone' / 'push_chunked.sh'

ADB = r'''#!/bin/sh
set -eu
[ "$1" = -s ] && [ -n "$2" ] || exit 90
serial=$2
shift 2
echo "$serial" >> "$TMPDIR/calls"
[ "$serial" != "${OFFLINE:-}" ] || exit 1
[ "$1" = shell ] && [ "$2" = -T ] || exit 91
shift 2
getprop() { [ "$1" = ro.serialno ] && echo "${PHONE_ID:-USB123}"; }
cat() {
    if [ -n "${TINY:-}" ]; then
        n=0; [ -e "$TMPDIR/tiny" ] && n=$(command cat "$TMPDIR/tiny")
        if [ "$n" -lt "$TINY" ]; then
            dd bs=1 count=1 2>/dev/null
            printf '%s\n' "$((n + 1))" > "$TMPDIR/tiny"
            return 17
        fi
    fi
    if [ "${INTERRUPT:-}" ] && [ "$serial" = USB123 ]; then
        if [ ! -e "$TMPDIR/cut" ]; then
            dd bs=1 count=4 2>/dev/null
            touch "$TMPDIR/cut"
            if [ "$INTERRUPT" = once ]; then return 0; fi
        fi
        if [ "$INTERRUPT" = always ]; then return 17; fi
    fi
    command cat > "$TMPDIR/sent"
    if [ "${CORRUPT:-}" ]; then tr b B < "$TMPDIR/sent"; else command cat "$TMPDIR/sent"; fi
}
set +eu
eval "$*"
'''


class TransferTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        adb = self.root / 'adb'
        adb.write_text(ADB)
        adb.chmod(0o755)
        self.src = self.root / 'weights.bin'
        self.src.write_bytes(b'\x00\r\n\xffbinary data')
        self.remote = self.root / 'phone'
        self.remote.mkdir()
        self.dest = self.remote / self.src.name
        self.dest.write_bytes(b'previous')

    def push(self, **env):
        settings = dict(PATH=f'{self.root}:{os.environ["PATH"]}', TMPDIR=str(self.root),
                        ADB_SERIAL='USB123')
        settings.update(env)
        return subprocess.run([PUSH, self.src, self.remote], cwd=self.root, env=settings,
                              capture_output=True, text=True, timeout=15)

    def test_manifest_digest_is_binding(self):
        for expected in ('0' * 64, '', '123; touch injection'):
            with self.subTest(expected=expected):
                result = self.push(EXPECTED_SHA256=expected)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertEqual(self.dest.read_bytes(), b'previous')
                self.assertFalse((self.remote / 'injection').exists())

    def test_corrupt_upload_does_not_replace_previous_file(self):
        result = self.push(CORRUPT='1')
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.dest.read_bytes(), b'previous')
        self.assertIn('checksum', result.stderr.lower())

    def test_rerun_only_sends_missing_suffix(self):
        data = self.src.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        result = self.push(INTERRUPT='always')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.dest.read_bytes(), b'previous')
        part, = (p for p in self.remote.iterdir() if p != self.dest)
        self.assertIn(digest, part.name)
        self.assertEqual(part.read_bytes(), data[:4])

        result = self.push(ADB_SERIAL='', SERIAL='USB123', EXPECTED_SHA256=digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'sent').read_bytes(), data[4:])
        self.assertEqual(self.dest.read_bytes(), data)
        self.assertEqual(list(self.remote.iterdir()), [self.dest])

    def test_retries_short_stream_even_on_clean_eof(self):
        result = self.push(INTERRUPT='once')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / 'sent').read_bytes(), self.src.read_bytes()[4:])
        self.assertEqual(self.dest.read_bytes(), self.src.read_bytes())

    def test_uses_only_named_wifi_if_usb_drops(self):
        wifi = '192.0.2.1:5555'
        result = self.push(INTERRUPT='always', WIFI_SERIAL=wifi, SERIAL='OTHER')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set((self.root / 'calls').read_text().splitlines()), {'USB123', wifi})
        self.assertEqual((self.root / 'sent').read_bytes(), self.src.read_bytes()[4:])
        self.assertEqual(self.dest.read_bytes(), self.src.read_bytes())

    def test_wifi_ip_reassigned_to_different_phone(self):
        wifi = '192.0.2.1:5555'
        result = self.push(OFFLINE='USB123', WIFI_SERIAL=wifi, PHONE_ID='OTHER')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(wifi, (self.root / 'calls').read_text().splitlines())
        self.assertEqual(list(self.remote.iterdir()), [self.dest])
        self.assertEqual(self.dest.read_bytes(), b'previous')

    def test_oversized_stale_stage_is_discarded(self):
        digest = hashlib.sha256(self.src.read_bytes()).hexdigest()
        stale = self.remote / f'.qwen-{digest}.part'
        stale.write_bytes(self.src.read_bytes() + b'stale bytes')
        result = self.push(EXPECTED_SHA256=digest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.dest.read_bytes(), self.src.read_bytes())
        self.assertEqual(list(self.remote.iterdir()), [self.dest])

    def test_progressing_retries_are_not_limited_to_three(self):
        result = self.push(TINY='4')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.dest.read_bytes(), self.src.read_bytes())
        self.assertEqual((self.root / 'tiny').read_text().strip(), '4')

    def test_offline_retries_are_bounded_and_targeted(self):
        result = self.push(OFFLINE='USB123')
        self.assertNotEqual(result.returncode, 0)
        calls = (self.root / 'calls').read_text().splitlines()
        self.assertEqual(set(calls), {'USB123'})
        self.assertGreater(len(calls), 1)
        self.assertLessEqual(len(calls), 6)

    def test_no_implicit_target(self):
        for serial in ('', '   ', 'USB123 OTHER'):
            with self.subTest(serial=serial):
                result = self.push(ADB_SERIAL=serial, WIFI_SERIAL='192.0.2.1:5555')
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.root / 'calls').exists())

    def test_directory_is_not_a_published_file(self):
        self.dest.unlink()
        self.dest.mkdir()
        result = self.push()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(list(self.dest.iterdir()))

    def test_linked_stage_cannot_modify_previous_file(self):
        digest = hashlib.sha256(self.src.read_bytes()).hexdigest()
        part = self.remote / f'.qwen-{digest}.part'
        for link in ('symlink', 'hardlink'):
            with self.subTest(link=link):
                if link == 'symlink':
                    part.symlink_to(self.dest.name)
                else:
                    # GNU cp creates a fresh inode by default; keep the link in
                    # place in a copied filesystem to exercise the remote check.
                    os.link(self.dest, part)
                try:
                    result = self.push()
                finally:
                    if part.is_symlink() or part.exists():
                        part.unlink()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.dest.read_bytes(), b'previous')

    def test_remote_path_is_literal(self):
        self.src = self.src.rename(self.root / "-file's $(touch injected)")
        self.remote = self.root / "new dir; touch injected; '"
        result = self.push()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.remote / self.src.name).read_bytes(), self.src.read_bytes())
        self.assertFalse(list(self.root.rglob('injected')))

    def test_stage_path_is_reserved(self):
        digest = hashlib.sha256(self.src.read_bytes()).hexdigest()
        self.src = self.src.rename(self.root / f'.qwen-{digest}.part')
        self.src.write_bytes(self.src.read_bytes() + b'!')
        result = self.push()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(list(self.remote.iterdir()), [self.dest])
        self.assertEqual(self.dest.read_bytes(), b'previous')