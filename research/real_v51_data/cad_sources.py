"""Resolve four part trees from the project's pinned LDraw public mirror, data files only."""
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'tools'))
from omr_import import safe_name
from fetch_omr_dependencies import BASE, DEST, SHA, refs

IDS = ['3022','3031','41682','99206']
LOCAL = HERE / 'ldraw'

def get(name):
    for prefix in ('parts/','p/'):
        rel = prefix + safe_name(name)
        if not re.fullmatch(r'(?:parts|p)/[a-z0-9_./-]+\.dat', rel):
            raise ValueError('Invalid part name')
        for base in (DEST, LOCAL):
            path = base / rel
            if path.is_file():
                return rel, path, path.read_bytes()
    for prefix in ('parts/','p/'):
        rel = prefix + safe_name(name)
        try:
            with urllib.request.urlopen(BASE + rel, timeout=15) as response:
                raw = response.read(1_000_001)
        except urllib.error.HTTPError as ex:
            if ex.code == 404:
                continue
            raise
        if len(raw) > 1_000_000 or not raw.startswith(b'0 '):
            raise ValueError('Invalid part data')
        path = LOCAL/rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return rel, path, raw
    raise ValueError('Missing dependency ' + name)

def main():
    manifest = {}
    pending = {n+'.dat' for n in IDS}
    while pending:
        if len(pending)+len(manifest)>300:
            raise ValueError('Dependency budget exceeded')
        name = pending.pop()
        if name in manifest:
            continue
        rel,path,raw=get(name)
        lines=raw.decode('utf-8-sig').splitlines()
        info=dict(path=path.relative_to(PROJECT).as_posix(),source=BASE+rel,sha256=hashlib.sha256(raw).hexdigest())
        info['part_license'] = next((s for s in lines if s.startswith('0 !LICENSE')), None)
        if not info['part_license']:
            raise ValueError('Missing license in ' + name)
        manifest[name]=info
        pending.update(n for n in refs(lines) if n not in manifest)
    result=dict(commit=SHA,ids=IDS,files=dict(sorted(manifest.items())),model_geometry='LDraw Library',user_data=False)
    (HERE/'cad-sources.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('LDraw data files',len(manifest),'new',sum(row['path'].startswith('research/') for row in manifest.values()))

if __name__ == '__main__':
    main()
