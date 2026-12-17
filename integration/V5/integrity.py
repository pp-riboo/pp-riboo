from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
def check():
    for k,v in json.loads((ROOT/'files.json').read_bytes()).items():
        if hashlib.sha256((ROOT/k).read_bytes()).hexdigest()!=v:raise ValueError('file mismatch')
