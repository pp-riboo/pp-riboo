"""Recover intact central directory entries from the truncated public ZIP.
Does NOT claim the original archive is complete. Each retrieved member must
independently pass size and CRC validation before use.
"""
from pathlib import Path
import urllib.request,struct,json
ROOT=Path(__file__).resolve().parent
URL='https://drive.usercontent.google.com/download?id=1gbLhaOiUsnfuYrKHe5TAd3IlUteya267&export=download&confirm=t'
TOTAL=23349690368;START=TOTAL-16_000_000
req=urllib.request.Request(URL+f'&range_probe={START}',headers={'Range':f'bytes={START}-{TOTAL-1}'})
with urllib.request.urlopen(req,timeout=120) as r:
 assert r.status==206 and r.headers['Content-Range']==f'bytes {START}-{TOTAL-1}/{TOTAL}'
 data=r.read(16_000_001)
assert len(data)==16_000_000
(ROOT/'sources/eca-central-partial.bin').write_bytes(data)
rows=[];pos=0
while True:
 pos=data.find(b'PK\x01\x02',pos)
 if pos<0 or pos+46>len(data):break
 v=struct.unpack_from('<4s6H3I5H2I',data,pos);n,e,c=v[10:13];end=pos+46+n+e+c
 if end>len(data):break
 try:name=data[pos+46:pos+46+n].decode('utf-8')
 except UnicodeDecodeError:pos+=4;continue
 size,compressed,offset=v[9],v[8],v[16];extra=data[pos+46+n:pos+46+n+e];p=0
 while p+4<=len(extra):
  tag,num=struct.unpack_from('<HH',extra,p);payload=extra[p+4:p+4+num];p+=4+num
  if tag==1:
   q=0
   if size==0xffffffff:size=struct.unpack_from('<Q',payload,q)[0];q+=8
   if compressed==0xffffffff:compressed=struct.unpack_from('<Q',payload,q)[0];q+=8
   if offset==0xffffffff:offset=struct.unpack_from('<Q',payload,q)[0]
 if name.startswith('SCANet_data/'):
  rows.append(dict(name=name,size=size,compressed=compressed,offset=offset,crc=v[7],method=v[4]))
 pos=end
out=dict(archive_complete=False,missing_eocd=True,zip_bytes=TOTAL,recovered_entries=len(rows),rows=rows)
(ROOT/'sources/eca-index-partial.json').write_text(json.dumps(out,indent=2))
print(json.dumps(dict(count=len(rows),first=rows[:2],last=rows[-2:],json_examples=[r for r in rows if r['name'].endswith('.json')][:4])),flush=True)
