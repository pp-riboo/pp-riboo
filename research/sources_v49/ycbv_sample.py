"""Anonymous bounded ZIP Range sample from official YCB-V TRAIN archives.

Parses multi-volume ZIP metadata without downloading entire archives. Never
executes source code or pickle. The global transfer cap is 95 MB.
"""
from pathlib import Path
import urllib.request,json,struct,zlib,binascii,hashlib,io
from PIL import Image
HERE=Path(__file__).resolve().parent
BASE='https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/'
CAP=95_000_000
used=0

def sha(b):return hashlib.sha256(b).hexdigest()

def fetch(name,start,end):
 global used
 assert 0<=start<=end and used+end-start+1<=CAP
 request=urllib.request.Request(BASE+name,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
 with urllib.request.urlopen(request,timeout=60) as response:
  assert response.status==206 and response.headers.get('Content-Range','').startswith(f'bytes {start}-'),(response.status,'range-not-honored')
  blob=response.read(end-start+2)
 assert len(blob)==end-start+1
 used+=len(blob)
 return blob

class RemoteZip:
 def __init__(self,volumes):
  self.volumes=volumes
  last,size=volumes[-1];begin=max(0,size-65557);tail=fetch(last,begin,size-1);index=tail.rfind(b'PK\x05\x06');assert index>=0
  e=struct.unpack_from('<4s4H2LH',tail,index);cdsize,offset,cdisk=e[5],e[6],e[2]
  if tail[index-20:index-16]==b'PK\x06\x07':
   _,disk,zoff,totaldisks=struct.unpack_from('<4sLQL',tail,index-20)
   record=fetch(volumes[disk][0],zoff,zoff+55)
   z=struct.unpack('<4sQ2H2L4Q',record);assert z[0]==b'PK\x06\x06';cdisk,cdsize,offset=z[5],z[8],z[9]
  # Per-instance masks make the full directory very large. A bounded prefix is
  # sufficient for the first complete training scene; it is not a full catalog.
  downloaded=min(cdsize,8_000_000)
  central=fetch(volumes[cdisk][0],offset,offset+downloaded-1);(HERE/(last+'.central')).write_bytes(central)
  self.complete=downloaded==cdsize
  self.members=[];position=0
  while position+46<=len(central):
   a=struct.unpack_from('<4s6H3L5H2L',central,position);assert a[0]==b'PK\x01\x02'
   nl,el,cl=a[10:13]
   if position+46+nl+el+cl>len(central):break
   name=central[position+46:position+46+nl].decode('utf-8');extra=central[position+46+nl:position+46+nl+el]
   usize,csize,local,disk=a[9],a[8],a[16],a[13];p=0
   while p+4<=len(extra):
    kind,n=struct.unpack_from('<2H',extra,p);block=extra[p+4:p+4+n];p+=4+n
    if kind!=1:continue
    cursor=0
    values=[usize,csize,local,disk]
    for j,width in enumerate([8,8,8,4]):
     if values[j]==(0xffff if j==3 else 0xffffffff):values[j]=int.from_bytes(block[cursor:cursor+width],'little');cursor+=width
    usize,csize,local,disk=values
   self.members.append(dict(name=name,uncompressed=usize,compressed=csize,offset=local,disk=disk,method=a[4],crc=a[7]))
   position+=46+nl+el+cl
  self.index={r['name']:r for r in self.members}
  print('catalog',last,'entries_read',len(self.members),'central_total',cdsize,'prefix_read',downloaded,flush=True)

 def read(self,name):
  r=self.index[name];filename,size=self.volumes[r['disk']];header=fetch(filename,r['offset'],r['offset']+29)
  a=struct.unpack('<4s5H3L2H',header);assert a[0]==b'PK\x03\x04';start=r['offset']+30+a[9]+a[10]
  assert start+r['compressed']<=size,'member crosses volume; bounded sample must choose another member'
  compressed=fetch(filename,start,start+r['compressed']-1)
  blob=zlib.decompress(compressed,-15) if r['method']==8 else compressed
  assert r['method'] in [0,8] and len(blob)==r['uncompressed'] and binascii.crc32(blob)&0xffffffff==r['crc']
  return blob

def main():
 tree=json.loads((HERE/'ycbv-tree.json').read_text());sizes={r['path']:r['size'] for r in tree}
 data=RemoteZip([(p,sizes[p]) for p in ['ycbv_train_real.z01','ycbv_train_real.zip']])
 (HERE/'ycbv-train-catalog.json').write_text(json.dumps(data.members),encoding='utf-8')
 rgb=next(r['name'] for r in data.members if '/rgb/' in r['name'] and r['name'].endswith(('.png','.jpg')))
 folder=rgb.split('/rgb/')[0];frame=int(Path(rgb).stem);out=HERE/'ycbv_train_sample';out.mkdir(exist_ok=True);records=[]
 def save(member,output):
  blob=data.read(member);(out/output).write_bytes(blob);records.append(dict(source_member=member,path=output,bytes=len(blob),sha256=sha(blob),crc_valid=True));return blob
 color=save(rgb,'rgb.png');im=Image.open(io.BytesIO(color));im.load();assert im.mode=='RGB'
 # Keep source CRC evidence; derived image omits EXIF regardless of source metadata.
 im.convert('RGB').save(out/'rgb-stripped.png')
 gt=json.loads(save(folder+'/scene_gt.json','scene_gt.json'))
 camera=json.loads(save(folder+'/scene_camera.json','scene_camera.json'))
 info=json.loads(save(folder+'/scene_gt_info.json','scene_gt_info.json'))
 instances=gt[str(frame)];assert len(instances)>1
 for i in range(len(instances)):
  name=f'{folder}/mask_visib/{frame:06d}_{i:06d}.png'
  if name in data.index:save(name,f'mask_visib_{i:06d}.png')
 objects=sorted({v['obj_id'] for v in instances});models=RemoteZip([('ycbv_models.zip',sizes['ycbv_models.zip'])])
 for objid in objects[:1]:
  member=next(r['name'] for r in models.members if r['name'].endswith(f'obj_{objid:06d}.ply'))
  blob=models.read(member);target=f'obj_{objid:06d}.ply';(out/target).write_bytes(blob);records.append(dict(source_archive='ycbv_models.zip',source_member=member,path=target,bytes=len(blob),sha256=sha(blob),crc_valid=True))
 report=dict(source='https://huggingface.co/datasets/bop-benchmark/ycbv',official_split='train_real',LEGO=False,frame=frame,scene=folder,object_ids=objects,instances=len(instances),rgb_images=1,transferred_bytes=used,transfer_cap=CAP,training_used=False,evaluation_used=False,files=records)
 (HERE/'ycbv-sample.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
