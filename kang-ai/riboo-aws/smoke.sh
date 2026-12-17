#!/bin/bash
set -eu
url=${1:-http://127.0.0.1:8000}
case "$url" in
  https://*|http://127.0.0.1:*) ;;
  *) echo "Use HTTPS or loopback" >&2; exit 1;;
esac
test_http() {
  result=$(curl --max-time 10 -sS -X "$1" -o /dev/null -w '%{http_code}' "$url$2")
  echo "$1 $2 -> $result"
  [[ "$result" == "$3" ]]
}
test_http GET /healthz 200
test_http GET /v1/guide-library.json 200
test_http GET /v1/products 401
test_http POST /v1/guide-library.json 405
if [[ "$url" == https://* ]] || curl -fsS "$url/healthz" | grep -q inspection-queue; then
  test_http GET /v1/inspections 405
  test_http POST '/v1/inspections?product=31146&step=truck-01' 401
  test_http POST /v1/worker/claim 401
else
  test_http GET /v1/inspections 404
fi
curl --max-time 10 -fsS "$url/v1/guide-library.json" | python3 -c '
import hashlib, sys
if hashlib.sha256(sys.stdin.buffer.read()).hexdigest() != "342ad624d8fa3e1666243e2af05067e05acb54b29e6badc69a3d3137d70e6bea":
    raise SystemExit("Unexpected guide contents")
print("Guide SHA-256 OK")'
