"""Common paths and deterministic provenance for the v51 experiment."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent
PREVIOUS = RESEARCH / "target_v50_eval"
MODEL = RESEARCH / "real_v51"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()
