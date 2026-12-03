"""Sparse acquisition of CC BY4 public photo/render data; no entire ZIP download."""
from pathlib import Path
import json,urllib.request,struct,hashlib,zlib,io,re,time,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
from PIL import Image
HERE=Path(__file__).resolve().parent;SOURCE=HERE.parent/'vision_v46_data'
META=json.loads((SOURCE/'classification-partial-index.json').read_text());URL=META['content_url'];MAX_IMAGES=150_000_000
STORAGE_URL=None;STOP=threading.Event()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def sha(b):return hashlib.sha256(b).hexdigest()
def portion(start,length):
 global STORAGE_URL
 for attempt in range(4):
  try:
   if STOP.is_set():raise RuntimeError('Stopped after server rate limit')
   req=urllib.request.Request(STORAGE_URL or URL,headers={'Range':f'bytes={start}-{start+length-1}'})
   with urllib.request.urlopen(req,timeout=60) as r:
    if r.status!=206 or not r.headers['Content-Range'].startswith(f'bytes {start}-'):raise RuntimeError('Range not honored')
    if STORAGE_URL is None:STORAGE_URL=r.geturl()
    data=r.read(length+1)
   if len(data)!=length:raise RuntimeError('Wrong range length')
   return data
  except urllib.error.HTTPError as ex:
   if ex.code==429:STOP.set();raise
   if attempt==3:raise
   time.sleep(2+attempt)
  except Exception:
   if STOP.is_set():raise
   if attempt==3:raise
   time.sleep(1+attempt)
def directory():
 folder=HERE/'central';folder.mkdir(exist_ok=True);total=META['central_size'];size=4*1024*1024;parts=[(start,min(size,total-start)) for start in range(0,total,size)]
 def fetch(job):
  off,n=job;p=folder/f'{off:09d}.bin'
  if not p.exists() or p.stat().st_size!=n:p.write_bytes(portion(META['central_offset']+off,n))
  return off,n
 with ThreadPoolExecutor(max_workers=4) as pool:
  for k,f in enumerate(as_completed([pool.submit(fetch,j) for j in parts]),1):f.result();print('central range',k,'/',len(parts),flush=True)
 data=b''.join((folder/f'{off:09d}.bin').read_bytes() for off,n in parts);out=[];p=0
 while p+46<=len(data):
  assert data[p:p+4]==b'PK\x01\x02';flags,method=struct.unpack_from('<HH',data,p+8);crc,cs,us=struct.unpack_from('<3L',data,p+16);n,e,c=struct.unpack_from('<3H',data,p+28);local=struct.unpack_from('<L',data,p+42)[0];name=data[p+46:p+46+n].decode('utf-8' if flags&0x800 else 'cp437');extra=data[p+46+n:p+46+n+e];q=0
  while q+4<=len(extra):
   tag,ln=struct.unpack_from('<HH',extra,q);val=extra[q+4:q+4+ln];q+=4+ln
   if tag==1:
    z=0
    if us==0xffffffff:us=struct.unpack_from('<Q',val,z)[0];z+=8
    if cs==0xffffffff:cs=struct.unpack_from('<Q',val,z)[0];z+=8
    if local==0xffffffff:local=struct.unpack_from('<Q',val,z)[0]
  if name.lower().endswith(('.jpg','.jpeg','.png')) and len(name.split('/'))==3 and name.startswith(('photos/','renders/')):out.append(dict(name=name,method=method,crc32=crc,compressed=cs,uncompressed=us,local_offset=local))
  p+=46+n+e+c
 assert p==len(data);print('central parsed',len(out),'images',flush=True);write(HERE/'central-summary.json',dict(bytes=len(data),sha256=sha(data),zip_entries=META['total_entries'],image_entries=len(out),full_archive_downloaded=False));return out
def family_id(s):
 m=re.match(r'^(\d+)',s);return m.group(1) if m else s.lower()
def group(r):
 domain,part,name=r['name'].split('/')
 if domain=='photos':
  m=re.search(r'_(\d{10,13})(?=\.[^.]+$)',name)
  if m:
   ts=int(m.group(1));ts=ts if len(m.group(1))>=13 else ts*1000;return f'photo:{ts//30000}',f'photo:{ts}'
  return 'photo:'+re.sub(r'^c\d+_','',Path(name).stem),'photo:'+re.sub(r'^c\d+_','',Path(name).stem)
 return 'render:'+part+':'+name.rsplit('_',1)[-1].split('.')[0],'render:'+part+':'+name.rsplit('_',1)[-1].split('.')[0]
def select(records):
 parents={}
 def find(x):
  parents.setdefault(x,x)
  if parents[x]!=x:parents[x]=find(parents[x])
  return parents[x]
 def union(a,b):
  a,b=find(a),find(b)
  if a!=b:parents[max(a,b)]=min(a,b)
 for r in records:
  domain,part,name=r['name'].split('/');find(family_id(part))
  if domain=='renders':
   alias=re.match(r'^(\d+[a-z]*)_',name)
   if alias:union(family_id(part),family_id(alias.group(1)))
 families={p:find(p) for p in parents};split={f:('train' if int(sha(('v47-split:'+f).encode())[:8],16)%100<70 else ('dev' if int(sha(('v47-split:'+f).encode())[:8],16)%100<85 else 'test')) for f in set(families.values())};buckets={};groups={};exact={}
 for r in records:
  domain,part,_=r['name'].split('/');family=families[family_id(part)];role=split[family];capture,original=group(r);r.update(part_id=part,canonical_family=family,split=role,domain='photo' if domain=='photos' else 'render',source_group=capture,original_group=original);buckets.setdefault(part,{}).setdefault(r['domain'],[]).append(r);groups.setdefault(capture,set()).add(role);exact.setdefault(original,set()).add(role)
 conflict={g for g,s in groups.items() if len(s)>1};exact_conflict={g for g,s in exact.items() if len(s)>1};eligible={};rejected=0
 for part,domains in buckets.items():
  if set(domains)!=set(['photo','render']):continue
  good={}
  for domain,rr in domains.items():
   unique={}
   for r in sorted(rr,key=lambda r:sha(('v47-member:'+r['name']).encode())):
    if r['source_group'] in conflict or r['original_group'] in exact_conflict:rejected+=1;continue
    unique.setdefault(r['source_group'],r)
   good[domain]=list(unique.values())
  if min(map(len,good.values()))>=6:eligible[part]=good
 # At most one directory per known alias family. Prefer100+families and all split roles.
 selected=[];used=set();counts={k:0 for k in ['train','dev','test']}
 for part in sorted(eligible,key=lambda p:sha(('v47-part:'+p).encode())):
  r=eligible[part]['photo'][0];family=r['canonical_family'];role=r['split']
  if family in used or counts[role]>=dict(train=90,dev=20,test=20)[role]:continue
  used.add(family);counts[role]+=1
  for domain in ['photo','render']:selected.extend(eligible[part][domain][:6])
 assert min(counts.values())>=10,(counts,len(eligible));assert len(selected)>1000
 write(HERE/'split-frozen.json',dict(seed='v47-split/v47-member/v47-part',unit='numeric family unioned with render filename aliases; one part directory per family',ratio=[70,15,15],counts=counts,available_shared_parts=len(eligible),cross_split_capture_blocks_rejected=len(conflict),cross_split_exact_originals_rejected=len(exact_conflict),members_rejected=rejected,photo_group='global30-second original timestamp block; exact timestamp kept too; crop prefix ignored',canonical_family_map=families,part_split_frozen_before_images=True,selection_revision='sixeachdomain after429; global timestamp parser handles original-D11 and original_partID variants; no performance feedback',test_not_used_for_performance=True))
 write(HERE/'selection.json',selected);print('FROZEN SELECTION',counts,'images',len(selected),flush=True);return selected
def download(selected):
 budget=0;guard=threading.Lock();done=[];errors=[];dest=HERE/'images';dest.mkdir(exist_ok=True);prior=json.loads((HERE/'manifest.partial.json').read_text()) if (HERE/'manifest.partial.json').exists() else [];prior={r['source_member']:r for r in prior}
 def one(r):
  nonlocal budget
  if r['name'] in prior:
   row=prior[r['name']];row.update(source_group=r['source_group'],original_group=r['original_group']);assert sha((HERE/row['path']).read_bytes())==row['sha256'];return row
  assert r['compressed']<2_000_000 and r['uncompressed']<10_000_000
  assert re.fullmatch(r'[A-Za-z0-9_-]+',r['part_id'])
  size=30+len(r['name'].encode('utf-8'))+128+r['compressed']
  with guard:
   budget+=size;assert budget<=MAX_IMAGES
  record=portion(r['local_offset'],size);assert record[:4]==b'PK\x03\x04';n,e=struct.unpack_from('<HH',record,26);start=30+n+e;body=record[start:start+r['compressed']] if start+r['compressed']<=len(record) else portion(r['local_offset']+start,r['compressed']);raw=zlib.decompress(body,-15) if r['method']==8 else body;assert len(raw)==r['uncompressed'] and (zlib.crc32(raw)&0xffffffff)==r['crc32'];im=Image.open(io.BytesIO(raw));im.load();a=im.convert('RGB');a=Image.frombytes('RGB',a.size,a.tobytes());name=f'{r["part_id"]}-{r["domain"]}-{sha(r["name"].encode())[:14]}.png';path=dest/name;a.save(path);assert not Image.open(path).getexif();return dict(part_id=r['part_id'],canonical_family=r['canonical_family'],split=r['split'],domain=r['domain'],path=path.relative_to(HERE).as_posix(),source_member=r['name'],source_group=r['source_group'],original_group=r['original_group'],sha256=sha(path.read_bytes()),pixel_sha256=sha(a.size[0].to_bytes(4,'little')+a.size[1].to_bytes(4,'little')+a.tobytes()),source_sha256=sha(raw),size=list(a.size),crc32_valid=True,exif_removed=True)
 portion(selected[0]['local_offset'],30)
 with ThreadPoolExecutor(max_workers=2) as pool:
  futures={pool.submit(one,r):r for r in selected}
  for f in as_completed(futures):
   try:done.append(f.result())
   except Exception as ex:errors.append(dict(member=futures[f]['name'],error=type(ex).__name__))
   if STOP.is_set():
    for pending in futures:pending.cancel()
    write(HERE/'manifest.partial.json',done);write(HERE/'errors.json',errors);raise RuntimeError('Server429: acquisition paused without bypass')
   if (len(done)+len(errors))%100==0:write(HERE/'manifest.partial.json',done);write(HERE/'errors.json',errors);print('acquired',len(done),'errors',len(errors),'/',len(selected),flush=True)
 done.sort(key=lambda r:r['source_member']);byhash={}
 for r in done:byhash.setdefault(r['pixel_sha256'],set()).add(r['split'])
 bad={h for h,s in byhash.items() if len(s)>1};kept=[r for r in done if r['pixel_sha256'] not in bad]
 write(HERE/'manifest.json',kept);write(HERE/'errors.json',errors);write(HERE/'acquisition-summary.json',dict(images_requested=len(selected),images_crc_decoded=len(done),images_kept=len(kept),cross_split_duplicate_pixel_hashes=len(bad),cross_split_duplicate_images_excluded=len(done)-len(kept),image_payload_and_headers_bytes=budget,full_zip_downloaded=False,errors=len(errors),train_count=sum(r['split']=='train' for r in kept),dev_count=sum(r['split']=='dev' for r in kept),test_count=sum(r['split']=='test' for r in kept),photos=sum(r['domain']=='photo' for r in kept),renders=sum(r['domain']=='render' for r in kept),training_run=False,personal_data_submitted=False));print('ACQUISITION DONE',len(kept),'errors',len(errors),flush=True)
def main():
 write(HERE/'source.json',dict(name='LEGO bricks for training classification network',doi='https://doi.org/10.34808/rcza-jy08',page='https://mostwiedzy.pl/en/open-research-data/lego-bricks-for-training-classification-network,202309140842198941751-0',license='https://creativecommons.org/licenses/by/4.0',creators=['Tomasz Maria Boiński','Sławomir Zaraziński','Bartosz Śledź'],attribution='Official dataset creators and DOI; names preserved from source JSON-LD, emails omitted',source_archive_bytes=META['zip_size'],download_url=URL,derived_png_exif_stripped=True,correspondence='part identity, not exact pose or assembly-error labels',metadata_contains_no_user_information=True))
 selected=json.loads((HERE/'selection.json').read_text()) if (HERE/'selection.json').exists() else select(directory());download(selected)
if __name__=='__main__':main()
