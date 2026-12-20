import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


HAVE_BUILD_INPUTS = bool(os.getenv("NORD_RUNTIME_VOCAB") and os.getenv("ANDROID_NDK_HOME"))


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "phone/prepare_runtime.py"


def is_static(path):
    data = path.read_bytes()
    phoff = struct.unpack_from("<Q", data, 32)[0]
    size = struct.unpack_from("<H", data, 54)[0]
    count = struct.unpack_from("<H", data, 56)[0]
    return all(struct.unpack_from("<I", data, phoff + i * size)[0] != 3 for i in range(count))


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pack = Path(tmp.name)
        self.runtime = self.pack / "runtime"
        self.vocab = self.pack / "vocab-qwen4.gguf"

    def use_vocab(self):
        shutil.copyfile(os.environ["NORD_RUNTIME_VOCAB"], self.vocab)

    def prepare(self, *args):
        return subprocess.run([sys.executable, "-B", SCRIPT, self.pack, *args],
                              cwd=self.pack, text=True, capture_output=True)

    def test_engine_name_comes_from_manifest(self):
        spec = importlib.util.spec_from_file_location("prepare_runtime", SCRIPT)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.runtime_files({"engine": "nord-test"}),
                         ("nord-test", "nordchat", "vocab.txt", "merges.txt", "vocab.json.gz"))
        for bad in ("", "other", "nord-", "nord-../x", "nord-a/b", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                module.runtime_files({"engine": bad})

    def test_refuses_existing_runtime(self):
        self.runtime.mkdir()
        sentinel = self.runtime / "nord-r13"
        sentinel.write_bytes(b"keep me")
        result = self.prepare("--ndk", self.pack)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("runtime already exists", result.stderr)
        self.assertEqual(sentinel.read_bytes(), b"keep me")

    def test_checks_manifest_before_loading_gguf_or_building(self):
        self.vocab.write_bytes(b"not the release vocab")
        result = self.prepare("--ndk", self.pack)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertIn(self.vocab.name, result.stderr)
        self.assertEqual(list(self.pack.iterdir()), [self.vocab])

    def test_requires_ndk_when_env_is_unset(self):
        env = {k: v for k, v in os.environ.items() if k != "ANDROID_NDK_HOME"}
        result = subprocess.run([sys.executable, "-B", SCRIPT, self.pack],
                                cwd=self.pack, env=env, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ANDROID_NDK_HOME", result.stderr)

    @unittest.skipUnless(os.getenv("NORD_RUNTIME_VOCAB"), "set NORD_RUNTIME_VOCAB to a real vocab-qwen4.gguf")
    def test_missing_compiler_does_not_publish_runtime(self):
        self.use_vocab()
        result = self.prepare("--ndk", self.pack / "no-ndk")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NDK compiler", result.stderr)
        self.assertEqual(list(self.pack.iterdir()), [self.vocab])

    @unittest.skipUnless(os.getenv("NORD_RUNTIME_VOCAB"), "set NORD_RUNTIME_VOCAB to a real vocab-qwen4.gguf")
    def test_rejects_non_aarch64_outputs(self):
        fake = self.pack / "fake-ndk"
        compiler = fake / "toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang"
        compiler.parent.mkdir(parents=True)
        compiler.write_text("""#!/bin/sh
while [ "$#" -gt 0 ]; do
  if [ "$1" = "-o" ]; then shift; out=$1; fi
  shift
done
printf 'not an ELF\n' > "$out"
""")
        compiler.chmod(0o755)
        self.use_vocab()
        result = self.prepare("--ndk", fake)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AArch64 ELF", result.stderr)
        self.assertFalse(self.runtime.exists())

    @unittest.skipUnless(HAVE_BUILD_INPUTS, "set NORD_RUNTIME_VOCAB and ANDROID_NDK_HOME for a real build")
    def test_failed_build_does_not_publish_runtime(self):
        fake = self.pack / "fake-ndk"
        compiler = fake / "toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang"
        compiler.parent.mkdir(parents=True)
        compiler.write_text("#!/bin/sh\necho fake NDK >&2\nexit 1\n")
        compiler.chmod(0o755)
        self.use_vocab()
        result = self.prepare("--ndk", fake)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fake NDK", result.stderr)
        self.assertEqual(set(p.name for p in self.pack.iterdir()), {fake.name, self.vocab.name})

    @unittest.skipUnless(HAVE_BUILD_INPUTS, "set NORD_RUNTIME_VOCAB and ANDROID_NDK_HOME for a real build")
    def test_real_build(self):
        self.use_vocab()
        result = self.prepare()  # use ANDROID_NDK_HOME
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        again = self.prepare()
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("runtime already exists", again.stderr)
        names = {"nord-r13", "nordchat", "vocab.txt", "merges.txt", "vocab.json.gz"}
        self.assertTrue(self.runtime.is_dir(), "no runtime published")
        self.assertEqual({p.name for p in self.runtime.iterdir()}, names | {"SHA256SUMS"})
        self.assertEqual([p.name for p in self.pack.iterdir() if p.name.startswith(".runtime-")], [])
        lines = (self.runtime / "SHA256SUMS").read_text().splitlines()
        expected = [hashlib.sha256((self.runtime / name).read_bytes()).hexdigest() + "  " + name
                    for name in names]
        self.assertCountEqual(lines, expected)
        for name in ("nord-r13", "nordchat"):
            path = self.runtime / name
            self.assertTrue(os.access(path, os.X_OK))
            with path.open("rb") as f:
                elf = f.read(64)
                self.assertEqual(elf[:4], b"\x7fELF", name)
                self.assertEqual(elf[4], 2, name)  # ELFCLASS64
                self.assertEqual(struct.unpack("<H", elf[18:20])[0], 183, name)  # EM_AARCH64
        self.assertTrue(is_static(self.runtime / "nordchat"))
        with (self.runtime / "nord-r13").open("rb") as f:
            self.assertIn(b"--serve", f.read(1 << 20))
        with gzip.open(self.runtime / "vocab.json.gz", "rt", encoding="utf-8") as f:
            web = json.load(f)
        self.assertEqual(set(web), {"t", "m", "special"})
        self.assertEqual(len(web["t"]), 248320)
        self.assertEqual(len(web["m"]), 247587)
        self.assertEqual(web["t"][248046], "<|im_end|>")
        self.assertEqual(web["special"], list(range(248044, 248320)))
        for name, key in (("vocab.txt", "t"), ("merges.txt", "m")):
            self.assertEqual((self.runtime / name).read_bytes(),
                             ("\n".join(web[key]) + "\n").encode("utf-8"))