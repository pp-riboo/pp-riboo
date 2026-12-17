"""Loopback-only guide preview before S3/RDS registration."""
import secrets
from pathlib import Path
import uvicorn
from service import create_app

if __name__ == "__main__":
    raw = Path(__file__).with_name("guide-library.json").read_bytes()
    # No persistent API key for this temporary smoke-test server.
    uvicorn.run(create_app(raw, secrets.token_urlsafe(40)), host="127.0.0.1",
                port=8000, access_log=False, proxy_headers=False)
