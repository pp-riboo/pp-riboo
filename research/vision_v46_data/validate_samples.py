"""Validate a tiny public photo/render subset sharing part IDs, without full ZIP."""
from pathlib import Path
import json,struct,zlib,hashlib,io
from probe_directory import portion,HERE
from PIL import Image

def parse(data):
 p=data.find(b'PK\x01\x02');out=[]
 while p>=0 and p+46<=len(data) and data[p:p+4]==b'PK\x01\x02':
  flags,method=struct.unpack_from('<HH',data,p+8);crc,csize,usize=struct.unpack_from('<3L',data,p+16);n,e,c=struct.unpack_from('<3H',data,p+28);local=struct.unpack_from('<L',data,p+42)[0]
  if p+46+n+e+c>len(data):break
  name=data[p+46:p+46+n].decode('utf-8' if flags&0x800 else 'cp437');extra=data[p+46+n:p+46+n+e];j=0
  while j+4<=len(extra):
   typ,ln=struct.unpack_from('<HH',extra,j);value=extra[j+4:j+4+ln];j+=4+ln
   if typ==1:
    k=0
    if usize==0xffffffff:usize=struct.unpack_from('<Q',value,k)[0];k+=8
    if csize==0xffffffff:csize=struct.unpack_from('<Q',value,k)[0];k+=8
    if local==0xffffffff:local=struct.unpack_from('<Q',value,k)[0]
  out.append(dict(name=name,method=method,crc32=crc,compressed=csize,uncompressed=usize,local_offset=local));p+=46+n+e+c
 return out

def main():
 listing=json.loads((HERE/'classification-partial-index.json').read_text());url=listing['content_url'];photos=[r for r in listing['records'] if r['name'].lower().endswith('.jpg')];photo_parts={r['name'].split('/')[1] for r in photos};renders=[];meta_bytes=0
 for offset in [8*1024*1024,12*1024*1024,16*1024*1024]:
  b=portion(url,listing['central_offset']+offset,1024*1024);meta_bytes+=len(b);rr=parse(b);print('window examples',[r['name'] for r in rr[:2]],flush=True);renders += [r for r in rr if r['name'].startswith('renders/') and r['name'].lower().endswith(('.jpg','.jpeg','.png'))];overlap=photo_parts&{r['name'].split('/')[1] for r in renders};print('metadata window',offset,'matched parts',len(overlap),flush=True)
  if len(overlap)>=3:break
 overlap=sorted(photo_parts&{r['name'].split('/')[1] for r in renders})[:3];assert overlap
 source=[]
 for part in overlap:
  source += [r for r in photos if r['name'].split('/')[1]==part][:2]
  source += [r for r in renders if r['name'].split('/')[1]==part][:2]
 result=[];total=0;folder=HERE/'validated-samples';folder.mkdir(exist_ok=True)
 for i,r in enumerate(source):
  assert r['compressed']<2_000_000 and r['uncompressed']<5_000_000;head=portion(url,r['local_offset'],30);assert head[:4]==b'PK\x03\x04';nl,el=struct.unpack_from('<HH',head,26);body=portion(url,r['local_offset']+30+nl+el,r['compressed']);total+=30+len(body);assert total<20_000_000;raw=zlib.decompress(body,-15) if r['method']==8 else body;assert len(raw)==r['uncompressed'];assert zlib.crc32(raw)&0xffffffff==r['crc32']
  im=Image.open(io.BytesIO(raw));im.load();clean=im.convert('RGB');dest=folder/f'{i:02d}-{r["name"].split("/")[0]}-{r["name"].split("/")[1]}.png';clean.save(dest);assert not Image.open(dest).getexif()
  result.append(dict(part_id=r['name'].split('/')[1],domain=r['name'].split('/')[0],source_member=r['name'],source_sha256=hashlib.sha256(raw).hexdigest(),crc32_valid=True,image=dest.relative_to(HERE).as_posix(),size=list(clean.size),exif_removed=True));print('validated',len(result),r['name'],flush=True)
 report=dict(license=listing['license'],url=url,matched_parts=overlap,metadata_bytes=meta_bytes,image_bytes=total,images=result,used_for_training=False,part_identity_correspondence=True,exact_pose_pairs=False,assembly_error_labels=False,full_archive_downloaded=False)
 (HERE/'validated-samples.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(HERE/'render-partial-index.json').write_text(json.dumps(dict(partial=True,records=renders),indent=2),encoding='utf-8')
if __name__=='__main__':main()
