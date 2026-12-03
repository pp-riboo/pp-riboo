import json,hashlib,urllib.request,time,zipfile,struct,zlib,importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
def sha(b):return hashlib.sha256(b).hexdigest()
def get(url,cap=20_000_000):
 for k in range(4):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'public-research-fetch'}),timeout=60) as f:b=f.read(cap+1)
   if len(b)>cap:raise ValueError('cap exceeded')
   return b
  except Exception:
   if k==3:raise
   time.sleep(k+1)
def main():
 tree=json.loads((ROOT/'source/PIXIE-dataset-tree.json').read_text());commit=tree['sha'];files=[x for x in tree['tree'] if x['type']=='blob'];groups={}
 for f in files:
  p=f['path']
  if '/data/' in p and p.lower().endswith(('.jpg','.png','.jpeg')):groups.setdefault('/'.join(p.split('/')[:4]),[]).append(f)
 selected=[]
 for group,rows in sorted(groups.items()):
  rows=sorted(rows,key=lambda x:x['path']);selected +=[rows[round(i*(len(rows)-1)/4)] for i in range(5)]
 selected +=[f for f in files if f['path'] in [f'dataset/model{i}/model{i}.obj' for i in range(1,5)] or f['path'].endswith('.mtl') or f['path'] in ['README.md','LICENSE.md']]
 (ROOT/'source/pixie-selection.json').write_text(json.dumps({'commit':commit,'selected':selected,'protocol_sha256':sha((ROOT/'protocol.json').read_bytes())},indent=2));base='https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/'+commit+'/';records=[]
 def pixie(f):
  p=(ROOT/'public/pixie'/f['path']).resolve();assert p.is_relative_to(ROOT.resolve());p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():p.write_bytes(get(base+f['path']))
  b=p.read_bytes();assert len(b)==f['size'];assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==f['sha'];return {'source':f['path'],'path':p.relative_to(ROOT).as_posix(),'sha256':sha(b),'bytes':len(b),'split':'external_test' if '/data/' in f['path'] else 'canonical_or_attribution'}
 with ThreadPoolExecutor(max_workers=8) as pool:
  for job in as_completed([pool.submit(pixie,f) for f in selected]):records.append(job.result())
 (ROOT/'source/pixie-acquisition.json').write_text(json.dumps({'records':records,'commit':commit,'bytes':sum(r['bytes'] for r in records),'uploads':False},indent=2));print('PIXIE acquired',len(records),flush=True)
 spec=importlib.util.spec_from_file_location('remote_mad',R/'lego_mad/download_subset.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);remote=module.RemoteZipReader(module.URL)
 with zipfile.ZipFile(remote) as archive:members=[f for f in archive.infolist() if not f.is_dir() and f.filename.split('/')[1] in ['Bear','Puppy','Turtle','Whale'] and any(s in f.filename for s in ['/train/good/','/test/Missing/','/test/good/','/ground_truth/Missing/'])]
 def mad(f):
  p=(ROOT/'public/mad'/f.filename).resolve();assert p.is_relative_to(ROOT.resolve());p.parent.mkdir(parents=True,exist_ok=True)
  if not p.exists():
   start=f.header_offset;end=min(remote.length-1,start+30+len(f.filename.encode())+len(f.extra)+f.compress_size+65536)
   for k in range(4):
    try:
     req=urllib.request.Request(module.URL,headers={'Range':f'bytes={start}-{end}'})
     with urllib.request.urlopen(req,timeout=90) as response:
      assert response.status==206 and response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/');chunk=response.read(end-start+1)
     assert chunk[:4]==b'PK\x03\x04';n,e=struct.unpack_from('<HH',chunk,26);packed=chunk[30+n+e:30+n+e+f.compress_size];b=packed if f.compress_type==0 else zlib.decompress(packed,-15);assert len(b)==f.file_size and zlib.crc32(b)&0xffffffff==f.CRC;p.write_bytes(b);break
    except Exception:
     if k==3:raise
     time.sleep(k+1)
  b=p.read_bytes();assert len(b)==f.file_size and zlib.crc32(b)&0xffffffff==f.CRC
  return {'source':f.filename,'path':p.relative_to(ROOT).as_posix(),'sha256':sha(b),'bytes':len(b),'split':'development' if '/Whale/' in f.filename else 'training'}
 rows=[]
 with ThreadPoolExecutor(max_workers=6) as pool:
  for job in as_completed([pool.submit(mad,f) for f in members]):
   rows.append(job.result())
   if len(rows)%50==0:print('MAD acquired',len(rows),'/',len(members),flush=True)
 (ROOT/'source/mad-acquisition.json').write_text(json.dumps({'records':rows,'url':module.URL,'bytes':sum(r['bytes'] for r in rows),'uploads':False},indent=2));print('acquisition complete',len(rows),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:print('Acquisition failed',type(e).__name__,getattr(e,'code',''),flush=True);raise SystemExit(1)
