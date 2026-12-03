from acquire_eca import ROOT,URL
import urllib.request,json
rows=json.loads((ROOT/'sources/eca-index-partial.json').read_text())['rows']
r=next(r for r in rows if r['name'].endswith('005689/info.json'))
start=r['offset']-200000;end=r['offset']+200000
req=urllib.request.Request(URL+f'&diagnostic={start}',headers={'Range':f'bytes={start}-{end}'})
with urllib.request.urlopen(req,timeout=60) as f:
 b=f.read(end-start+1);print(f.status,f.headers.get('Content-Range'))
(ROOT/'sources/eca-member-check.bin').write_bytes(b)
print('expected',r,'offset_bytes',b[200000:200030].hex(),'filename_position',b.find(r['name'].encode()),'first_local_signature',b.find(b'PK\x03\x04'))
