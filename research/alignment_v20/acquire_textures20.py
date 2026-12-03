"""Official DTD train1 textures for background augmentation, never evaluation."""
from pathlib import Path
import urllib.request,tarfile,json,hashlib,time
ROOT=Path(__file__).resolve().parent
def main():
 categories={'braided','chequered','grid','interlaced','knitted','matted','striped','woven'};cache=ROOT/'cache/dtd-r1.0.1.tar.gz';url='https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz';part=cache.with_suffix('.partial')
 if not cache.exists():
  with urllib.request.urlopen(url,timeout=90) as response,part.open('wb') as f:
   while True:
    chunk=response.read(1024*1024)
    if not chunk:break
    f.write(chunk)
  part.replace(cache)
 with tarfile.open(cache,'r:gz') as archive:
  names=archive.extractfile('dtd/labels/train1.txt').read().decode().splitlines();selected=[]
  for category in sorted(categories):
   candidates=sorted([n for n in names if n.split('/')[0]==category],key=lambda n:hashlib.sha256(('v20/'+n).encode()).hexdigest());assert len(candidates)==40;selected.extend(candidates[:12])
  records=[]
  for name in selected:
   b=archive.extractfile('dtd/images/'+name).read();path=ROOT/'public/dtd'/name;assert path.resolve().is_relative_to((ROOT/'public/dtd').resolve());path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b);records.append({'path':path.relative_to(ROOT).as_posix(),'source_name':name,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'split':'training_background_only'})
  member=next((m for m in archive.getmembers() if m.isfile() and Path(m.name).name.lower().startswith('readme')),None)
  if member:(ROOT/'source/DTD-README.txt').write_bytes(archive.extractfile(member).read())
 (ROOT/'source/dtd-acquisition.json').write_text(json.dumps({'url':url,'archive_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),'records':records,'count':len(records),'selection':'12 deterministic hash-selected train1 images from each of8 predeclared texture categories','purpose':'Research background augmentation only. Not LEGO captures, not defect labels, no evaluation use.','review_required_before_training':True,'uploads':False},indent=2));print('DTD acquired',len(records),'training-background candidates',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:print('DTD download failed',type(e).__name__,getattr(e,'code',''),flush=True);raise SystemExit(1)
