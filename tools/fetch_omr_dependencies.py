"""Download only public data dependencies at a pinned mirror commit; never code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,urllib.request,urllib.error
from omr_import import Importer,safe_name

ROOT=Path(__file__).resolve().parents[1]
SHA='7445329b39b9f28d23e0b4ee8121e9faddddc8fb'
BASE=f'https://raw.githubusercontent.com/kulits/ldraw-parts/{SHA}/ldraw/'
DEST=ROOT/'assets/ldraw-public'/SHA

def fetch(relative):
    name=safe_name(relative); p=DEST/name
    if p.exists(): return p.read_bytes()
    raw=urllib.request.urlopen(BASE+name,timeout=40).read(2_000_001)
    if len(raw)>2_000_000:raise ValueError('Data file exceeds limit')
    raw.decode('utf-8-sig')
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    return raw

def refs(lines):
    for line in lines:
        t=line.split(maxsplit=14)
        if len(t)==15 and t[0]=='1':yield safe_name(t[14])

def download(name):
    for prefix in ('parts/','p/'):
        try:return name,prefix+name,fetch(prefix+name)
        except urllib.error.HTTPError as e:
            if e.code!=404:raise
    raise ValueError('Missing in pinned mirror: '+name)

def main():
    model=Importer(ROOT/'research/ldraw/21340-1.mpd',DEST)
    pending=set(n for lines in model.sections.values() for n in refs(lines))-set(model.sections)
    seen=set(); manifest={}
    for name in ('CAreadme.txt','CAlicense.txt','CAlicense4.txt','LDConfig.ldr'):
        # Upstream support filenames preserve case unlike DAT references.
        raw=urllib.request.urlopen(BASE+name,timeout=40).read(2_000_000)
        DEST.mkdir(parents=True,exist_ok=True);(DEST/name).write_bytes(raw)
        manifest[name]=hashlib.sha256(raw).hexdigest()
    with ThreadPoolExecutor(max_workers=8) as pool:
        while pending:
            if len(seen)+len(pending)>2000:raise ValueError('Dependency limit exceeded')
            batch=sorted(pending);pending=set()
            for name,path,raw in pool.map(download,batch):
                seen.add(name);manifest[path]=hashlib.sha256(raw).hexdigest()
                pending.update(refs(raw.decode('utf-8-sig').splitlines()))
            pending-=seen;pending-=set(model.sections)
            print(json.dumps({'downloaded':len(seen),'remaining':len(pending)}),flush=True)
    result={'mirror':'https://github.com/kulits/ldraw-parts','commit':SHA,'upstream':'https://library.ldraw.org/library/updates/complete.zip','model':'research/ldraw/21340-1.mpd','model_sha256':model.model_hash,'files':manifest,'user_uploads':False}
    (DEST/'provenance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':
    try: main()
    except Exception as e: raise SystemExit('Dependency fetch failed: '+type(e).__name__)
