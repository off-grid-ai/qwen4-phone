#!/usr/bin/env bash
# Usage: ADB_SERIAL=... [WIFI_SERIAL=...] [EXPECTED_SHA256=...] push_chunked.sh LOCAL_FILE REMOTE_DIR
set -eu
exec python3 "$(dirname "$0")/transfer.py" "$@"
