#!/usr/bin/env bash
# phone/push.sh devices/<id>.yaml PACK_DIR; optional CTX=N. Stop the server first.
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: phone/push.sh PROFILE PACK_DIR' >&2; exit 2; }
profile=$1; pack=$2; runtime=$pack/runtime
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
opts=()
if [[ -n ${CTX:-} ]]; then opts+=(--ctx "$CTX"); fi
python3 "$root/phone/mkargs.py" "$profile" "${opts[@]}" > "$tmp/engine.args"

# Validate the complete file list before touching the phone. Never ask sha256sum
# to follow arbitrary paths from an external runtime's checksum file.
python3 - "$root/pack/manifest.json" "$pack" <<'PY' > "$tmp/files"
import hashlib, json, os, re, sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
engine = manifest['engine']
if not re.fullmatch(r'nord-[A-Za-z0-9][A-Za-z0-9._-]*', engine):
    sys.exit('Invalid engine name')
print(engine)
pack = Path(sys.argv[2])
for item in manifest['sha256']:
    name = item['name']
    if not re.fullmatch(r'[\w][\w.-]*', name, re.ASCII) or not re.fullmatch('[a-f0-9]{64}', item['sha256']):
        sys.exit('Invalid pack entry')
    if not (pack / name).is_file():
        sys.exit(f'Missing pack file: {name}')
    print('pack', 'nord', name, item['sha256'])

if os.environ.get('USE_DEVICE_RUNTIME') == '1':
    sys.exit(0)
runtime = pack / 'runtime'
sums = runtime / 'SHA256SUMS'
if not sums.is_file():
    sys.exit('Missing prepared runtime. See phone/RUNTIME.md.')
expected = {manifest['engine'], 'nordchat', 'vocab.txt', 'merges.txt', 'vocab.json.gz'}
for line in sums.read_text().splitlines():
    digest, _, name = line.partition('  ')
    if name not in expected:
        sys.exit('Unexpected or duplicate runtime entry')
    expected.remove(name)
    path = runtime / name
    if not path.is_file() or not path.stat().st_size or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        sys.exit(f'Missing or corrupt runtime file: {name}')
    print('runtime', 'nord' if name == engine else 'chat', name, digest)
if expected:
    sys.exit('Missing runtime checksums: ' + ', '.join(sorted(expected)))
PY

serial=$(awk '/^adb_serial:/{print $2}' "$profile")
[[ -n $serial && $serial != none && $serial != *[[:space:]]* ]] || { echo 'Need a single adb_serial' >&2; exit 2; }
wifi=$(awk '/^wifi_ip:/{print $2}' "$profile")
if [[ $wifi =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]]; then wifi+=:5555; else wifi=; fi
shell() { adb -s "$serial" shell "$1" </dev/null; }
send() {
  local path=$1 dest=$2 digest=${3:-} file=${1##*/} have
  if [[ -z $digest ]]; then digest=$(sha256sum < "$path"); digest=${digest%% *}; fi
  have=$(shell "if [ -f $dest/$file ]; then sha256sum $dest/$file; fi")
  if [[ ${have%% *} == "$digest" ]]; then echo "ok   $file"; return; fi
  ADB_SERIAL=$serial WIFI_SERIAL=$wifi EXPECTED_SHA256=$digest \
    "$root/phone/push_chunked.sh" "$path" "$dest" </dev/null
}

D=/data/local/tmp/nord; C=/data/local/tmp/chat
{
  read -r engine
  if [[ ${USE_DEVICE_RUNTIME:-} == 1 ]]; then
    echo 'Reusing operator-trusted binaries and vocabulary; no local runtime verification.' >&2
    shell "test -s $D/$engine && test -s $C/nordchat && test -s $C/vocab.txt &&
           test -s $C/merges.txt && test -s $C/vocab.json.gz"
  fi
  shell "mkdir -p $D $C"
  while read -r src dest name sum; do
    if [[ $src == runtime ]]; then dir=$runtime; else dir=$pack; fi
    send "$dir/$name" "/data/local/tmp/$dest" "$sum"
  done
} < "$tmp/files"
send "$root/phone/tune.sh" "$D"
for file in chat.sh engine.sh index.html tok.js; do send "$root/phone/chat/$file" "$C"; done
send "$tmp/engine.args" "$C"
# has_serve() needs the symlink and marker before the very first request.
shell "cd $D && chmod 755 $engine nordvis-android && ln -sf $engine nord &&
       cd $C && chmod 755 nordchat && ln -sf $D/nordvis-android nordvis &&
       ln -sf $D/mmproj-qwen4.gguf mmproj-qwen4.gguf &&
       ln -sf $D/vocab-qwen4.gguf vocab-qwen4.gguf && touch $C/serve"
cat "$tmp/engine.args"
