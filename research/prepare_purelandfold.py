"""Extract the downloaded, hash-pinned CC BY 4.0 PurelandFold archive.
Install pyarrow in the project venv or research/.deps, then run this script.
Images and FOLD geometry retain their authors' license; no output is a model prediction.
"""
from pathlib import Path
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.deps'))
import pyarrow.parquet as pq

def main():
    folder=ROOT/'purelandfold'
    archive=folder/'train-00000-of-00001.parquet'
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!='76cf5123b569837eedf696c8382beb0a5deea5cb93010d252bb5a5e072d129f0':
        raise ValueError('Archive differs from reviewed PurelandFold source; review provenance first.')
    rows=pq.read_table(archive).to_pylist()
    for row in rows:
        target=(folder/'extracted'/row['sequence']).resolve()
        if not target.is_relative_to((folder/'extracted').resolve()):raise ValueError('Invalid sequence path')
        target.mkdir(parents=True,exist_ok=True)
        (target/f"{row['step']:02d}.jpg").write_bytes(row['image']['bytes'])
        (target/f"{row['step']:02d}.fold").write_text(row['cp.fold'],encoding='utf-8')
    metadata=[{k:v for k,v in r.items() if k!='image'} for r in rows]
    (folder/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Extracted {len(rows)} photos / {len({r["sequence"] for r in rows})} sequences.')

if __name__=='__main__':main()
