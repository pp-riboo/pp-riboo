"""Pinned public OMR renders, separated by base product before model selection."""
from pathlib import Path
import urllib.request,json,hashlib,time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
ROOT=Path(__file__).resolve().parent
def get(url):
 with urllib.request.urlopen(url,timeout=60) as r:return r.read(5_000_001)
def main():
 meta=json.loads(get('https://huggingface.co/api/datasets/egnch/lego-3d'));rev=meta['sha']
 listing=json.loads((ROOT/'sources/lego3d-renders.bin').read_bytes())
 ids=[Path(r['path']).name for r in listing if r['type']=='directory']
 # Only one variant per base set; prevents cross-split alternate-build leakage.
 unique={}
 for key in sorted(ids):unique.setdefault(key.split('-')[0],key)
 ids=sorted(unique.values(),key=lambda x:hashlib.sha256(('v42-fixed:'+x).encode()).hexdigest())[:240]
 rows=[]
 for i,key in enumerate(ids):
  split='train' if i<160 else 'dev' if i<200 else 'test'
  for view in ('00','03','08','11'):rows.append(dict(product=key,view=view,split=split,path=f'lego3d/{key}/view_{view}.png'))
 protocol=dict(dataset='egnch/lego-3d',commit=rev,license_card='CC-BY-4.0',domain='synthetic_OMR_render',task='cross_view_retrieval_not_error_detection',selection='240 unique base sets from saved first directory page, SHA256 order',rows=rows,test_tuning=False)
 (ROOT/'multiview-protocol.json').write_text(json.dumps(protocol,indent=2))
 def fetch(r):
  target=ROOT/r['path'];target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():
   for attempt in range(3):
    try:
     b=get(f'https://huggingface.co/datasets/egnch/lego-3d/resolve/{rev}/renders/{r["product"]}/view_{r["view"]}.png')
     assert len(b)<5_000_000;target.write_bytes(b);break
    except Exception:
     if attempt==2:raise
     time.sleep(attempt+1)
  with Image.open(target) as im:im.verify()
  return dict(r,sha256=hashlib.sha256(target.read_bytes()).hexdigest())
 results=[]
 with ThreadPoolExecutor(max_workers=8) as pool:
  for row in pool.map(fetch,rows):
   results.append(row)
   if len(results)%120==0:print('public renders',len(results),'/',len(rows),flush=True)
 (ROOT/'multiview-acquisition.json').write_text(json.dumps(dict(commit=rev,rows=results,uploads=False),indent=2))
 print('acquisition_complete',len(results))
if __name__=='__main__':main()
