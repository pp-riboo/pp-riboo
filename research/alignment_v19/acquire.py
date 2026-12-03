import json,hashlib,urllib.request,struct,zlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 d=json.loads((ROOT/'source/mobilebrick-index.json').read_text());index={r['name']:r for r in d['rows']};groups={}
 for name in index:
  if '/image/' in name and name.endswith('.jpg'):groups.setdefault('/'.join(name.split('/')[:2]),[]).append(name)
 training=sorted([s for s in groups if s.startswith('train/')],key=lambda s:sha(('v19/'+s.split('/')[1]).encode()));split={s:('train' if i<40 else 'dev') for i,s in enumerate(training[:50])};split.update({s:'external' for s in groups if s.startswith('test/')});selected=[];records=[]
 for seq,role in split.items():
  files=sorted(groups[seq]);count={'train':30,'dev':20,'external':16}[role];ids=[round(i*(len(files)-1)/(count-1)) for i in range(min(count,len(files)))];assert len(set(ids))==len(ids)
  for i in ids:
   p=Path(files[i]);stem=p.stem
   for name in [files[i],seq+'/mask/'+stem+'.png',seq+'/pose/'+stem+'.txt',seq+'/intrinsic/'+stem+'.txt']:selected.append({**index[name],'split':role,'sequence':seq})
  selected.append({**index[seq+'/mesh/gt_mesh.ply'],'split':role,'sequence':seq})
 selection={'sequences':split,'files':selected,'protocol_sha256':sha((ROOT/'protocol.json').read_bytes()),'source_index_sha256':sha((ROOT/'source/mobilebrick-index.json').read_bytes())};selection_path=ROOT/'source/selection.json'
 if selection_path.exists():assert json.loads(selection_path.read_text())==selection
 else:selection_path.write_text(json.dumps(selection,indent=2))
 missing=[]
 for r in selected:
  p=ROOT/'public/mobilebrick'/r['name']
  if p.exists():
   b=p.read_bytes();assert len(b)==r['size'] and zlib.crc32(b)&0xffffffff==r['crc'];records.append({**r,'path':p.relative_to(ROOT).as_posix(),'sha256':sha(b)})
  else:missing.append(r)
 # Combine close ZIP ranges to avoid thousands of small requests. Bounded16MiB windows.
 jobs=[]
 for r in sorted(missing,key=lambda r:r['offset']):
  start=r['offset'];end=min(d['zip_bytes']-1,start+30+len(r['name'].encode())+65536+r['compressed'])
  if jobs and start-jobs[-1]['end']<=128*1024 and end-jobs[-1]['start']<=16*1024*1024:jobs[-1]['end']=max(jobs[-1]['end'],end);jobs[-1]['rows'].append(r)
  else:jobs.append({'start':start,'end':end,'rows':[r]})
 print('Selected',len(selected),'files;',len(jobs),'range requests;',round(sum(j['end']-j['start']+1 for j in jobs)/1e9,2),'GB transfer',flush=True)
 def fetch(job):
  start,end=job['start'],job['end']
  for attempt in range(4):
   try:
    with urllib.request.urlopen(urllib.request.Request(d['url'],headers={'Range':f'bytes={start}-{end}'}),timeout=60) as response:
     assert response.status==206 and response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/');chunk=response.read(end-start+1)
    assert len(chunk)==end-start+1;out=[]
    for r in job['rows']:
     offset=r['offset']-start;assert chunk[offset:offset+4]==b'PK\x03\x04';n,e=struct.unpack_from('<HH',chunk,offset+26);packed=chunk[offset+30+n+e:offset+30+n+e+r['compressed']];b=packed if r['compression']==0 else zlib.decompress(packed,-15);assert len(b)==r['size'] and zlib.crc32(b)&0xffffffff==r['crc'];p=(ROOT/'public/mobilebrick'/r['name']).resolve();assert p.is_relative_to(ROOT.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b);out.append({**r,'path':p.relative_to(ROOT).as_posix(),'sha256':sha(b)})
    return out
   except Exception:
    if attempt==3:raise
    time.sleep(attempt+1)
 with ThreadPoolExecutor(max_workers=12) as pool:
  for i,job in enumerate(as_completed([pool.submit(fetch,j) for j in jobs])):
   records.extend(job.result())
   if i%25==0:print('Acquired',len(records),'/',len(selected),flush=True)
 records.sort(key=lambda r:r['name']);(ROOT/'source/acquisition.json').write_text(json.dumps({'records':records,'bytes':sum(r['size'] for r in records),'uploads':False,'selection_sha256':sha(selection_path.read_bytes())},indent=2));print('Acquisition complete',len(records),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:print('Download failed',type(e).__name__,getattr(e,'code',''),flush=True);raise SystemExit(1)
