"""CRC-checked public members. No pickle loading or user data."""
from pathlib import Path
import urllib.request,struct,json,zlib,hashlib,argparse,time
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
URL='https://drive.usercontent.google.com/download?id=1gbLhaOiUsnfuYrKHe5TAd3IlUteya267&export=download&confirm=t'
def fetch(r):
    rel=r['name'].removeprefix('SCANet_data/data/incorrect_pred_dataset/')
    dest=(ROOT/'eca'/rel).resolve();assert dest.is_relative_to((ROOT/'eca').resolve())
    if not dest.exists():
        start=r['offset'];end=start+30+len(r['name'].encode())+r['compressed']+1024
        for attempt in range(3):
            try:
                req=urllib.request.Request(URL+f'&member_offset={start}',headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=90) as f:
                    assert f.status==206 and f.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
                    b=f.read(end-start+1)
                assert b[:4]==b'PK\x03\x04';n,e=struct.unpack_from('<HH',b,26)
                assert b[30:30+n].decode()==r['name']
                packed=b[30+n+e:30+n+e+r['compressed']]
                data=zlib.decompress(packed,-15) if r['method']==8 else packed
                assert len(data)==r['size'] and zlib.crc32(data)&0xffffffff==r['crc']
                dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);break
            except Exception:
                if attempt==2:raise
                time.sleep(attempt+1)
    data=dest.read_bytes();assert len(data)==r['size'] and zlib.crc32(data)&0xffffffff==r['crc']
    return dict(path=dest.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(data).hexdigest(),source_member=r['name'],domain='synthetic_assembly_error')
def main():
    rows=json.loads((ROOT/'sources/eca-index-partial.json').read_text())['rows']
    selected=[r for r in rows if Path(r['name']).name in ('info.json','pred_info.json')]
    with ThreadPoolExecutor(max_workers=5) as p:records=list(p.map(fetch,selected))
    (ROOT/'sources/eca-acquisition.json').write_text(json.dumps(dict(archive_complete=False,records=records),indent=2))
    print('CRC verified metadata',len(records))
if __name__=='__main__':main()
