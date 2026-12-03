"""Resumable bounded Range fallback for the slow public training archive."""
import hashlib,json,time,urllib.request,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent/'origami'
def main():
    meta=json.loads((ROOT/'source.json').read_text());info=next(f for f in meta['files'] if f['key']=='train.zip')
    total=info['size'];step=8*1024*1024;cache=ROOT/'chunks';cache.mkdir(exist_ok=True)
    def chunk(start):
        end=min(total-1,start+step-1);p=cache/str(start)
        if p.exists() and p.stat().st_size==end-start+1:return p
        for attempt in range(4):
            try:
                url=f'https://zenodo.org/records/20526453/files/train.zip?download=1&part={start}'
                req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=90) as r:
                    assert r.status==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{total}'
                    data=r.read(end-start+2)
                assert len(data)==end-start+1
                p.write_bytes(data);print('range',start,end,flush=True);return p
            except Exception:
                if attempt==3:raise
                time.sleep(attempt+1)
    with ThreadPoolExecutor(max_workers=6) as pool:parts=list(pool.map(chunk,range(0,total,step)))
    target=ROOT/'train.range.zip'
    with target.open('wb') as f:
        for p in parts:f.write(p.read_bytes())
    assert hashlib.md5(target.read_bytes()).hexdigest()==info['checksum'].split(':')[1]
    target.replace(ROOT/'train.zip')
    base=(ROOT/'extracted').resolve()
    with zipfile.ZipFile(ROOT/'train.zip') as z:
        for m in z.infolist():
            p=(base/m.filename).resolve();assert p.is_relative_to(base)
            if not m.is_dir():
                p.parent.mkdir(parents=True,exist_ok=True)
                if not p.exists():p.write_bytes(z.read(m))
    print('train ZIP validated and extracted',flush=True)
if __name__=='__main__':main()
