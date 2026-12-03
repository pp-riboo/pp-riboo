"""Anonymous, pinned public ZIP subset; no account/credential files are read."""
import json,urllib.request,urllib.parse,struct,zlib,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
def main():
 d=json.loads((ROOT/'source/lad-zip.json').read_text());selected=[r for r in d['rows'] if '/real_photos/' in r['name'] or r['name'].endswith('dataset.yaml')];records=[]
 def fetch(r):
  p=(ROOT/'public/lad'/r['name']).resolve();assert p.is_relative_to(ROOT.resolve());p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():
   url='https://www.kaggle.com/api/v1/datasets/download/tanakamujaya/lego-assembly-detection-dataset/'+urllib.parse.quote(r['name'],safe='')+'?datasetVersionNumber=2'
   for attempt in range(4):
    try:
     with urllib.request.urlopen(url,timeout=60) as f:b=f.read(r['size']+1)
     assert len(b)==r['size'] and zlib.crc32(b)&0xffffffff==r['crc'];p.write_bytes(b);break
    except Exception:
     if attempt==3:raise
     time.sleep(attempt+1)
  b=p.read_bytes();assert len(b)==r['size'] and zlib.crc32(b)&0xffffffff==r['crc'];return {'source':r['name'],'path':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)}
 with ThreadPoolExecutor(max_workers=3) as pool:
  for job in as_completed([pool.submit(fetch,r) for r in selected]):
   records.append(job.result())
   if len(records)%50==0:print('LAD',len(records),'/',len(selected),flush=True)
 (ROOT/'source/lad-acquisition.json').write_text(json.dumps({'records':records,'version':2,'source_url':d['url'],'license':'CC-BY-4.0','uploads':False},indent=2));print('LAD complete',len(records),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:print('Download failed',type(e).__name__,getattr(e,'code',''),flush=True);raise SystemExit(1)
