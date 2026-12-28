#!/usr/bin/env bash
# End-to-end HTTP integration test for POST /v1/images/generations (flux2-klein).
# Usage: run_test.sh <assets_dir> <ref_512.png> [port]
# Requires: curl, python3 (base64 decode), the built binaries next to this script.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ASSETS="${1:?usage: run_test.sh ASSETS_DIR REF_PNG [port]}"
REF="${2:?usage: run_test.sh ASSETS_DIR REF_PNG [port]}"
PORT="${3:-8181}"
OUT="$(mktemp -d)"
FAIL=0

log() { printf '  %s\n' "$*"; }
pass() { printf 'PASS: %s\n' "$*"; }
fail() { printf 'FAIL: %s\n' "$*"; FAIL=1; }

"$HERE/test_flux2_http_server" --assets "$ASSETS" --port "$PORT" 2>"$OUT/server.log" &
SRV=$!
trap 'kill $SRV 2>/dev/null; rm -rf "$OUT"' EXIT

for _ in $(seq 1 600); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { fail "server did not come up"; cat "$OUT/server.log"; exit 1; }
pass "server up on :$PORT"

# --- validation cases (fast) ---
code() { curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/images/generations" -H 'Content-Type: application/json' -d "$1"; }
for tc in '{"prompt":"x","steps":20}|steps!=4' \
          '{"prompt":"x","size":"513x513"}|size not multiple of 16' \
          '{"prompt":"x","seed":"abc"}|seed non-integer' \
          '{"prompt":"x","seed":-1}|seed negative' \
          '{"prompt":"x","n":2}|n!=1' \
          '{"prompt":"x","response_format":"url"}|response_format' \
          '{"size":"512x512"}|prompt missing'; do
    body="${tc%|*}"; name="${tc#*|}"
    got="$(code "$body")"
    [ "$got" = "400" ] && pass "400 $name" || fail "$name -> HTTP $got (attendu 400)"
done

# --- generation case: seed=42 vs golden (long: ~10 min on Zen 5) ---
printf '  generating seed=42 (may take ~10 min)...\n'
HTTP=$(curl -s -o "$OUT/resp.json" -w '%{http_code}' -X POST \
    "http://127.0.0.1:$PORT/v1/images/generations" \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"a red fox in the snow","seed":42,"steps":4,"size":"512x512","response_format":"b64_json"}')
[ "$HTTP" = "200" ] && pass "generation HTTP 200" || { fail "generation HTTP $HTTP"; cat "$OUT/resp.json"; }

python3 - "$OUT/resp.json" "$OUT/out.png" <<'PY' || FAIL=1
import json, base64, sys
resp = json.load(open(sys.argv[1]))
b64 = resp["data"][0]["b64_json"]
open(sys.argv[2], "wb").write(base64.b64decode(b64))
print("  PNG written:", len(base64.b64decode(b64)), "bytes")
PY

if [ -f "$OUT/out.png" ]; then
    "$HERE/check_png" "$OUT/out.png" "$REF" 255 8.0 27.0 && pass "PNG vs golden (mean<=8/255, PSNR>=27 dB; max informatif)" \
        || fail "PNG vs golden hors tolerance"
fi

[ "$FAIL" = "0" ] && echo "ALL PASS" || echo "FAILURES PRESENT"
exit "$FAIL"
