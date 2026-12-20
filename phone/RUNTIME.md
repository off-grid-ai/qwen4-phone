# Maintainer runtime provisioning

`phone/prepare_runtime.py` prepares the Android runtime for a local model pack. It is a maintainer
tool: it never downloads anything. `phone/push.sh` requires the resulting `PACK_DIR/runtime/`
directory; phone users need these prepared files, not an NDK or Python package. If a pack download
does not contain `runtime/`, obtain it from the maintainers or prepare it in a trusted maintainer
environment as below.

## Requirements

- Linux host with `make`, Python 3 and `gguf==0.19.0`
  (`python3 -m pip install gguf==0.19.0`). Only this tool needs `gguf`; the phone runtime does not.
- An Android NDK (tested with r30) containing
  `toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang`.
- `PACK_DIR/vocab-qwen4.gguf` matching the entry for `vocab-qwen4.gguf` in `pack/manifest.json`
  (SHA-256 `cbd095fac98a2b8fb3e2783a84ddcab122ad81bf474d1837ed016ee0f9173588`).
  The check uses the manifest in this checkout; the GGUF file is not copied into `runtime/`.

## Run

```sh
python3 phone/prepare_runtime.py PACK_DIR --ndk /path/to/android-ndk-r30
# or, using the default:
ANDROID_NDK_HOME=/path/to/android-ndk-r30 python3 phone/prepare_runtime.py PACK_DIR
```

The command produces `PACK_DIR/runtime/` only on success:

| File | Purpose |
| --- | --- |
| engine name from `pack/manifest.json` (currently `nord-r13`) | `make -B -C engine/nord nord-android NDK=...` engine binary |
| `nordchat` | statically linked `aarch64-linux-android29-clang -O2 -static` chat server |
| `vocab.txt` | `tokenizer.ggml.tokens`, one token per line |
| `merges.txt` | `tokenizer.ggml.merges`, one merge per line |
| `vocab.json.gz` | gzip JSON `{"t": [...], "m": [...], "special": [...]}` for the web UI |
| `SHA256SUMS` | GNU `sha256sum` format (`<hex>  <name>`) for exactly the five files above |

Verify the result with:

```sh
(cd PACK_DIR/runtime && sha256sum -c SHA256SUMS)
```

`special` lists every token whose `tokenizer.ggml.token_type` is not `NORMAL` (control and unused
entries included), matching the ids `tok.js` expects.

## Safeguards and assumptions

- An existing `PACK_DIR/runtime` is never overwritten or replaced; move it aside first.
- Tokenization and compilation happen in a temporary `.runtime-*` directory under `PACK_DIR`. The
  final `runtime` directory appears only by an atomic rename after all outputs and checks succeed;
  failures clean up the staging directory.
- The build runs in a staged copy of `engine/nord`, `engine/nvqb`, `engine/gpuoff`, and the OpenCL
  headers under `engine/gpu/third_party/OpenCL-Headers`. `engine/nord/nord-android` is never written
  into the tracked tree, and the NDK path is passed through a staging symlink to keep it safe in
  the Makefile recipe.
- Both binaries are checked as 64-bit little-endian AArch64 ELF files. `nordchat` must have no
  `PT_INTERP` program header (static). The engine must contain the `--serve` marker in its first
  MiB; it is the normal Android PIE built by the Makefile. Its filename follows
  `pack/manifest.json`'s `engine` field, which must be a safe `nord-...` basename.
- The NDK prebuilt host layout `linux-x86_64` is assumed, matching the existing Makefile and chat
  build instructions.
- `vocab.txt`, `merges.txt`, and `vocab.json.gz` are derived from GGUF metadata keys
  `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, and `tokenizer.ggml.token_type`. Both text files
  are UTF-8 with an LF after every entry (including the last), as counted by `engine/chat/nordchat.c`.

## Tests

Offline tests (skips the real build when its inputs are absent; all tests need a C compiler
for the chat-server test and Node 18+ for the browser test):

```sh
python3 -B -m unittest discover -s tests
python3 -B docs/cards/build.py --check
```

`phone/push.sh` also requires `runtime/SHA256SUMS`, and installs from a pack that includes the
runtime alongside the model files (the Hugging Face download is the model pack, not a binary
release). Real build integration tests need the `gguf` environment, the verified GGUF, and NDK:

```sh
NORD_RUNTIME_VOCAB=/path/to/vocab-qwen4.gguf \
ANDROID_NDK_HOME=/path/to/android-ndk-r30 \
/path/to/venv/bin/python -B -m unittest discover -s tests -v
```

They expect a few minutes for the builds and verify the published files, checksums, ELF headers,
static link, `--serve` marker, and tokenizer contents. Use a throwaway pack directory for manual
runs; do not leave `runtime/` build artifacts in the tracked tree.