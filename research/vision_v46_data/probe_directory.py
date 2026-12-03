"""Bounded public ZIP metadata probe; no complete dataset download."""
from pathlib import Path
import json,urllib.request,struct,hashlib,re
HERE=Path(__file__).resolve().parent

def portion(url,start,length):
 req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{start+length-1}'})
 with urllib.request.urlopen(req,timeout=60) as r:
  if r.status!=206:raise RuntimeError('Range request not honored')
  if not r.headers['Content-Range'].startswith(f'bytes {start}-'):raise RuntimeError('Unexpected range start')
  b=r.read(length+1)
  if len(b)!=length:raise RuntimeError('Incorrect range length')
 return b

def main():
 rows=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'));summaries=[]
 for dataset in rows:
  if dataset['name']!='classification':continue
  url=dataset['content_url'];size=int(dataset['probe']['content_range'].split('/')[1]);tail=portion(url,size-65557,65557);where=tail.rfind(b'PK\x05\x06');assert where>=0
  _,disk,cd_disk,entries_disk,entries,cd_size,cd_start,comment=struct.unpack_from('<4s4H2LH',tail,where)
  if entries==65535 or cd_start==0xffffffff:
   loc=tail.rfind(b'PK\x06\x07',0,where);assert loc>=0
   zstart=struct.unpack_from('<Q',tail,loc+8)[0];z=portion(url,zstart,56);fields=struct.unpack('<4sQ2H2L4Q',z);assert fields[0]==b'PK\x06\x06';entries=fields[7];cd_size=fields[8];cd_start=fields[9]
  chunk=portion(url,cd_start,min(2*1024*1024,cd_size));records=[];offset=0
  while offset+46<=len(chunk) and chunk[offset:offset+4]==b'PK\x01\x02':
   flags,method=struct.unpack_from('<HH',chunk,offset+8);crc,compressed,uncompressed=struct.unpack_from('<3L',chunk,offset+16);name_len,extra_len,comment_len=struct.unpack_from('<3H',chunk,offset+28);local=struct.unpack_from('<L',chunk,offset+42)[0]
   if offset+46+name_len+extra_len+comment_len>len(chunk):break
   name=chunk[offset+46:offset+46+name_len].decode('utf-8' if flags&0x800 else 'cp437');extra=chunk[offset+46+name_len:offset+46+name_len+extra_len];p=0
   while p+4<=len(extra):
    typ,n=struct.unpack_from('<HH',extra,p);value=extra[p+4:p+4+n];p+=4+n
    if typ==1:
     j=0
     if uncompressed==0xffffffff:uncompressed=struct.unpack_from('<Q',value,j)[0];j+=8
     if compressed==0xffffffff:compressed=struct.unpack_from('<Q',value,j)[0];j+=8
     if local==0xffffffff:local=struct.unpack_from('<Q',value,j)[0]
   records.append(dict(name=name,method=method,crc32=crc,compressed=compressed,uncompressed=uncompressed,local_offset=local));offset+=46+name_len+extra_len+comment_len
  result=dict(name=dataset['name'],license=dataset['license'],content_url=url,zip_size=size,total_entries=entries,central_size=cd_size,central_offset=cd_start,downloaded_metadata_bytes=len(tail)+len(chunk),partial_listing=True,records=records,full_archive_downloaded=False)
  (HERE/'classification-partial-index.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='records'}));print('records',len(records),'first',records[:2],'last',records[-2:])
if __name__=='__main__':main()
