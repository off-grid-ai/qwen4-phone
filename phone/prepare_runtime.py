#!/usr/bin/env python3
"""Build the Android runtime and chat tokenizer files for a local model pack."""
import argparse
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BASE_FILES = ("nordchat", "vocab.txt", "merges.txt", "vocab.json.gz")
CLANG = "toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang"


def runtime_files(manifest):
    name = manifest.get("engine")
    if not isinstance(name, str) or not re.fullmatch(r"nord-[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("pack manifest has an invalid engine name")
    return (name, *BASE_FILES)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tokenizer(vocab, out):
    try:
        from gguf import GGUFReader, TokenType
    except ImportError as exc:
        raise ValueError("install gguf==0.19.0 in the maintainer environment") from exc

    fields = GGUFReader(vocab).fields
    tokens = fields["tokenizer.ggml.tokens"].contents()
    merges = fields["tokenizer.ggml.merges"].contents()
    types = fields["tokenizer.ggml.token_type"].contents()
    special = [i for i, kind in enumerate(types) if kind != TokenType.NORMAL]

    # nordchat counts LF bytes, including the one after the last entry.
    for name, rows in (("vocab.txt", tokens), ("merges.txt", merges)):
        (out / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    web = json.dumps({"t": tokens, "m": merges, "special": special},
                     ensure_ascii=False, separators=(",", ":"))
    (out / "vocab.json.gz").write_bytes(gzip.compress(web.encode("utf-8"), mtime=0))


def check_elf(path, static):
    data = path.read_bytes()
    if (len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1
            or struct.unpack_from("<H", data, 18)[0] != 183):  # ELF64, little-endian, EM_AARCH64
        raise ValueError(f"{path.name} is not an AArch64 ELF binary")
    if static:
        phoff = struct.unpack_from("<Q", data, 32)[0]
        size = struct.unpack_from("<H", data, 54)[0]
        count = struct.unpack_from("<H", data, 56)[0]
        if any(struct.unpack_from("<I", data, phoff + i * size)[0] == 3
               for i in range(count)):  # PT_INTERP
            raise ValueError(f"{path.name} is not statically linked")


def build(work, ndk, out, engine_name):
    # The Makefile writes beside its sources. Mirror that layout in the staging area.
    engine = work / "engine"
    for name in ("nord", "nvqb", "gpuoff", "gpu/third_party/OpenCL-Headers"):
        shutil.copytree(ROOT / "engine" / name, engine / name,
                        ignore=shutil.ignore_patterns("nord-android*", "nord-host*"))
    # Keep the user-supplied path out of the Makefile's unquoted shell command.
    (work / "ndk").symlink_to(ndk)
    subprocess.run(["make", "-B", "-C", "engine/nord", "nord-android", "NDK=../../ndk"],
                   cwd=work, check=True)
    (engine / "nord/nord-android").rename(out / engine_name)
    subprocess.run([ndk / CLANG, "-O2", "-static", "-o", out / "nordchat",
                    ROOT / "engine/chat/nordchat.c"], cwd=work, check=True)
    check_elf(out / engine_name, static=False)
    check_elf(out / "nordchat", static=True)
    with (out / engine_name).open("rb") as f:
        if b"--serve" not in f.read(1 << 20):
            raise ValueError(f"{engine_name} has no --serve marker in its first MiB")


def prepare(pack, ndk):
    runtime = pack / "runtime"
    if runtime.exists() or runtime.is_symlink():
        raise ValueError(f"{runtime} already exists; move it aside first")

    vocab = pack / "vocab-qwen4.gguf"
    manifest = json.loads((ROOT / "pack/manifest.json").read_text(encoding="utf-8"))
    files = runtime_files(manifest)
    hashes = {entry["name"]: entry["sha256"] for entry in manifest["sha256"]}
    if sha256(vocab) != hashes.get(vocab.name):
        raise ValueError(f"SHA-256 mismatch for {vocab} against pack/manifest.json")
    if not os.access(ndk / CLANG, os.X_OK):
        raise ValueError(f"missing or non-executable NDK compiler: {ndk / CLANG}")

    # Build and tokenization happen in staging; the final rename is the commit point.
    with tempfile.TemporaryDirectory(dir=pack, prefix=".runtime-") as tmp:
        work = Path(tmp)
        out = work / "runtime"
        out.mkdir()
        write_tokenizer(vocab, out)
        build(work, ndk, out, files[0])
        sums = "".join(f"{sha256(out / name)}  {name}\n" for name in files)
        (out / "SHA256SUMS").write_text(sums, encoding="ascii")
        out.rename(runtime)
    print(f"Prepared {runtime}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, metavar="PACK_DIR")
    parser.add_argument("--ndk", type=Path, default=os.environ.get("ANDROID_NDK_HOME"),
                        help="Android NDK root (default: ANDROID_NDK_HOME)")
    args = parser.parse_args()
    if not args.ndk:
        parser.error("pass --ndk PATH or set ANDROID_NDK_HOME")
    try:
        prepare(args.pack.resolve(), args.ndk.resolve())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
