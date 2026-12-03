from pathlib import Path
import urllib.request,json
ROOT=Path(__file__).resolve().parent
base='https://drive.usercontent.google.com/download?id=1gbLhaOiUsnfuYrKHe5TAd3IlUteya267&export=download&confirm=t'
records=[]
for start,end in [(0,127),(23349690368-512,23349690367)]:
    req=urllib.request.Request(base+f'&range_probe={start}',headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=60) as f:
        b=f.read(end-start+2);row=dict(status=f.status,range=f.headers.get('Content-Range'),length=f.headers.get('Content-Length'),bytes=len(b),has_eocd=b'PK\x05\x06' in b,has_zip64=b'PK\x06\x06' in b,first16=b[:16].hex(),last16=b[-16:].hex())
    (ROOT/'sources'/f'eca-range-{start}.bin').write_bytes(b);records.append(row)
(ROOT/'sources/eca-tail-check.json').write_text(json.dumps(records,indent=2));print(json.dumps(records))
