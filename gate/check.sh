#!/usr/bin/env bash
# Check a phone against the release: the eight gate prompts through its chat server, answers compared word for word
# with the release answers (decoding is greedy and exact, so any difference means something is broken), then speed.
# Those answers are not in this repo: use gate/golden or set GOLDEN_DIR to their directory.
# usage: [GOLDEN_DIR=/path/to/release/answers] gate/check.sh devices/<id>.yaml
# Exit status: 0 all matched; 1 answer mismatch; 2 bad usage/reference/profile/sensor/HTTP/JSON/timing; 3 over 46 C.
set -eu
prompts=(code1 g1 g3 g5 g7 g13 t1 t3)
gate=$(dirname "$0")
golden=${GOLDEN_DIR:-$gate/golden}

# Release answers are not distributed with the prompts. Don't contact a phone without them.
missing=0
for p in "${prompts[@]}"; do
  ref=$golden/$p.txt
  if [[ ! -f $ref || ! -r $ref || ! -s $ref ]]; then
    echo "FAIL: missing, unreadable or empty release answer: $ref" >&2
    missing=1
  fi
done
if (( missing )); then
  echo "Set GOLDEN_DIR to the directory containing the release answers." >&2
  exit 2
fi

fail() { echo "FAIL: $*" >&2; exit 2; }
[[ $# == 1 && -f $1 && -r $1 ]] || fail "usage: gate/check.sh devices/<id>.yaml"
profile=$1
# The probe writes a single unquoted value per field, or 'none' if unavailable.
field() {
  awk -v key="$1:" 'index($0, key) == 1 {
    sub(/#.*/, ""); sub(/\r$/, "")
    if (++n != 1 || NF != 2 || tolower($2) == "none" || $2 ~ /[<>]/) exit 1
    print $2
  } END { if (!n) exit 1 }' < "$profile" || fail "missing or invalid $1 in $profile"
}
serial=$(field adb_serial)
ip=$(field wifi_ip)
sensor=$(field skin_sensor)
# adb shell passes this path to the phone's shell. Don't allow globs or commands.
[[ $sensor =~ ^/[a-zA-Z0-9._/-]+$ ]] || fail "invalid skin_sensor in $profile"
url=http://$ip:8080/v1/chat/completions
O=$gate/out-check; mkdir -p "$O" || fail "cannot create $O"; bad=0
for p in hi "${prompts[@]}"; do
  temp=$(adb -s "$serial" shell cat "$sensor/temp" </dev/null) || fail "cannot read skin sensor $sensor"
  temp=${temp%$'\r'}  # Allow adb's CRLF, not digits scraped from diagnostics or multiple lines.
  if [[ ! $temp =~ ^[0-9]{1,9}$ ]] || ! (( 10#$temp > 0 )); then fail "invalid skin sensor reading from $sensor"; fi
  if (( 10#$temp > 46000 )); then
    echo "STOP: phone at $((10#$temp/1000)) C, let it cool and run again"
    exit 3
  fi
  curl --fail -sS -m 900 "$url" -H 'Content-Type: application/json' -d "@$gate/rl/$p.json" \
    > "$O/$p.json" || fail "$p: chat request failed"
  status=0
  python3 - "$O/$p.json" "$golden/$p.txt" "$p" <<'PY' || status=$?
import json, math, sys
response, reference, prompt = sys.argv[1:]
try:
    with open(response, encoding='utf-8') as f:
        r = json.load(f)
    got = r['choices'][0]['message']['content']
    if not isinstance(got, str):
        raise ValueError('expected message content to be text')
    speed = r['timings']['predicted_per_second']
    try:
        valid_speed = not isinstance(speed, bool) and isinstance(speed, (int, float)) and speed > 0 and math.isfinite(speed)
    except OverflowError:
        valid_speed = False
    if not valid_speed:
        raise ValueError('predicted_per_second must be a positive finite number')
    display = f'{speed:5.2f}'
    if prompt == 'hi':  # Warmup: validate the response and timing, don't compare it.
        sys.exit(0)
    with open(reference, encoding='utf-8', newline='') as f:
        same = got == f.read()
except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
    print(f'FAIL: {prompt}: invalid response or reference: {e}', file=sys.stderr)
    sys.exit(2)
print(f"{prompt:6s} {display} tok/s  {'same as release' if same else 'DIFFERENT from release'}")
sys.exit(0 if same else 1)
PY
  case $status in
    0) ;;
    1) bad=1 ;;  # Still compare the rest of the prompts.
    *) exit 2 ;;
  esac
done
if (( bad )); then
  echo "FAIL: answers differ, see $O vs $golden"
  exit 1
fi
echo "PASS: answers match the release"
