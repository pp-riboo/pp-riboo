"""Riboo guide-only pilot. No upload, inference or CAD endpoints."""
import hashlib
import json
import re
import secrets
import ssl
from pathlib import Path

import boto3
import pymysql
from fastapi import FastAPI, Header, HTTPException, Response

CONFIG = Path("/etc/riboo-pilot/config.json")
CA = "/etc/riboo-pilot/seoul.pem"
REGION = "ap-northeast-2"
DIGEST = "342ad624d8fa3e1666243e2af05067e05acb54b29e6badc69a3d3137d70e6bea"
KEY = f"references/guide-pilot/{DIGEST}.json"
COUNTS = {"31040": 21, "21340": 6, "31146": 96}


def validate(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Guide checksum mismatch")
    data = json.loads(raw)
    counts = {b["product"]: len(b["steps"]) for b in data["books"]}
    if data["schema"] != 1 or counts != COUNTS or len(data["books"]) != len(counts):
        raise ValueError("Unknown guide format")
    return data


def settings(cfg=None):
    if cfg is None:
        cfg = json.loads(CONFIG.read_text())
    if not re.fullmatch(r"[a-z0-9-]+\.[a-z0-9]+\.ap-northeast-2\.rds\.amazonaws\.com", cfg["host"]):
        raise ValueError("Use the Seoul RDS instance endpoint")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", cfg["bucket"]):
        raise ValueError("Invalid bucket")
    if not re.fullmatch(r"\d{12}", cfg["owner"]) or len(cfg["api_key"]) < 32:
        raise ValueError("Check account ID or API key")
    return cfg


def db(cfg, user="riboo_guide", password=None, *, database="riboo"):
    return pymysql.connect(host=cfg["host"], port=3306, database=database,
                           user=user, password=cfg["password"] if password is None else password,
                           ssl=ssl.create_default_context(cafile=CA), charset="utf8mb4",
                           connect_timeout=5, read_timeout=8, write_timeout=8)


def storage(cfg):
    session = boto3.Session(region_name=REGION)
    creds = session.get_credentials()
    if not creds or creds.method != "iam-role":
        raise RuntimeError("Attach the school's EC2 instance profile")
    return session.client("s3"), dict(Bucket=cfg["bucket"], ExpectedBucketOwner=cfg["owner"], Key=KEY)


def fetch(client, obj):
    body = client.get_object(**obj)["Body"]
    try:
        raw = body.read(65537)
    finally:
        body.close()
    validate(raw)
    return raw


def rows(data):
    return [(b["product"], i, s["id"]) for b in data["books"]
            for i, s in enumerate(b["steps"], 1)]


def create_app(raw, api_key):
    data = validate(raw)
    if len(api_key) < 32:
        raise ValueError("Invalid key")
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False)

    @app.get("/healthz")
    def health():
        return {"status": "ok", "mode": getattr(app.state, "mode", "guides-only")}

    @app.api_route("/v1/guide-library.json", methods=["GET", "HEAD"])
    def library():
        return Response(raw, media_type="application/json",
                        headers={"Cache-Control": "public, max-age=300", "X-Content-Type-Options": "nosniff"})

    @app.get("/v1/products")
    def products(x_api_key: str = Header(default="")):
        if not secrets.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(401, "Unauthorized")
        return [{"product": b["product"], "steps": len(b["steps"])} for b in data["books"]]

    return app


def production():
    cfg = settings()
    raw = fetch(*storage(cfg))
    with db(cfg) as conn, conn.cursor() as cur:
        cur.execute("SELECT product, ordinal_no, step_id FROM riboo_guide_pilot WHERE digest=%s",
                    (DIGEST,))
        if sorted(cur.fetchall()) != sorted(rows(validate(raw))):
            raise RuntimeError("RDS step index differs from S3 guide")
    return create_app(raw, cfg["api_key"])
