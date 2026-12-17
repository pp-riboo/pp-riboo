#!/bin/bash
# Run on the management Mac. No master credentials required.
set -eu
cd "$(dirname "$0")"
bash connect.sh 'cd /opt/riboo-pilot && systemctl is-active --quiet riboo-pilot && sudo -n -u riboo-pilot .venv/bin/python -B -' <<'PY'
import json
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import service

cfg = service.settings()
client, obj = service.storage(cfg)
raw = service.fetch(client, obj)
data = service.validate(raw)
meta = client.head_object(**obj)
if meta.get("ServerSideEncryption") != "AES256":
    raise SystemExit("Unexpected S3 encryption")
print("S3: SSE-S3, SHA256 verified", len(raw), "bytes")
with service.db(cfg) as con, con.cursor() as cur:
    cur.execute("SHOW SESSION STATUS LIKE 'Ssl_version'")
    version = cur.fetchone()[1]
    if not version:
        raise SystemExit("No TLS")
    cur.execute("SELECT product, ordinal_no, step_id FROM riboo_guide_pilot WHERE digest=%s",
                (service.DIGEST,))
    records = cur.fetchall()
    if sorted(records) != sorted(service.rows(data)):
        raise SystemExit("Unexpected DB content")
    cur.execute("SHOW GRANTS")
    grants = [g[0] for g in cur.fetchall()]
    if len(grants) != 2 or not all(g.startswith(("GRANT SELECT ON", "GRANT USAGE ON")) for g in grants):
        raise SystemExit("Review DB permissions")
    print("MySQL:", version, len(records), "step IDs verified, SELECT only")

base = "http://127.0.0.1:8000"
with urlopen(base + "/v1/guide-library.json", timeout=8) as response:
    if response.read(65537) != raw:
        raise SystemExit("Guide API checksum mismatch")
try:
    urlopen(base + "/v1/products", timeout=8)
except HTTPError as error:
    if error.code != 401:
        raise
else:
    raise SystemExit("Anonymous access unexpected")
with urlopen(Request(base + "/v1/products", headers={"X-API-Key": cfg["api_key"]}), timeout=8) as response:
    if {p["product"]:p["steps"] for p in json.load(response)} != service.COUNTS:
        raise SystemExit("Unexpected products")
print("FastAPI: guide matches S3, products 401/200, products:", service.COUNTS)
PY
