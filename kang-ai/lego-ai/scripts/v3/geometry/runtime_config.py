"""Read run configuration; no source rewriting during execution."""
import os
import json
from pathlib import Path

def load_runtime():
    p = Path(os.environ["LEGO_V3_GEOMETRY_CONFIG"]).resolve()
    cfg = json.loads(p.read_text(encoding="utf-8"))
    root = p.parent
    if cfg["schema_version"] != 1 or cfg["workspace"] != str(root):
        raise ValueError("Invalid geometry workspace config")
    return cfg, root
