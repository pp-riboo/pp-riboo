"""Acquire public MAD-Sim normals/Missing only, excluding all six real evaluation designs."""
import json,hashlib,urllib.request,struct,zlib,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
def main():
    index=json.loads((ROOT/'sim-index.json').read_text(encoding='utf-8'));excluded={'Bird','Elephant','Parrot','Pig','Scorpion','Unicorn'}
    rows=[r for r in index['members'] if r['name'].split('/')[1][2:] not in excluded and any(t in r['name'] for t in ['/train/good/','/test/Missing/','/ground_truth/Missing/']) and r['name'].endswith('.png')]
    assert sum(r['compressed_bytes'] for r in rows)<700_000_000
    base=(ROOT/'public').resolve();base.mkdir(exist_ok=True)
    def one(r):
        p=(base/r['name']).resolve();assert p.is_relative_to(base);p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            start=r['offset'];end=min(index['zip_bytes']-1,start+30+len(r['name'].encode())+r['compressed_bytes']+2048)
            for attempt in range(4):
                try:
                    req=urllib.request.Request(index['url'],headers={'Range':f'bytes={start}-{end}','User-Agent':'public-research-fetch'})
                    with urllib.request.urlopen(req,timeout=90) as f:
                        assert f.status==206 and f.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/');data=f.read()
                    assert data[:4]==b'PK\x03\x04';ns,es=struct.unpack_from('<HH',data,26);packed=data[30+ns+es:30+ns+es+r['compressed_bytes']];raw=zlib.decompress(packed,-15) if r['compress_type']==8 else packed;assert len(raw)==r['bytes'] and zlib.crc32(raw)&0xffffffff==r['crc32'];p.write_bytes(raw);break
                except Exception:
                    if attempt==3:raise
                    time.sleep(attempt+1)
        data=p.read_bytes();assert len(data)==r['bytes'] and zlib.crc32(data)&0xffffffff==r['crc32']
        return {'path':p.relative_to(ROOT.parent).as_posix(),'zip_member':r['name'],'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'domain':'synthetic_render_or_hand_edited_render','category':r['name'].split('/')[1][2:]}
    # Fetch adjacent ZIP members together: substantially fewer public HTTP requests.
    pending=sorted([r for r in rows if not (base/r['name']).exists()],key=lambda r:r['offset']);groups=[]
    for r in pending:
        end=r['offset']+30+len(r['name'].encode())+r['compressed_bytes']+2048
        if groups and end-groups[-1][0]<4_000_000 and r['offset']-groups[-1][1]<100_000:
            groups[-1][1]=max(groups[-1][1],end);groups[-1][2].append(r)
        else:groups.append([r['offset'],end,[r]])
    def grouped(g):
        start,end,items=g;end=min(end,index['zip_bytes']-1)
        for attempt in range(4):
            try:
                req=urllib.request.Request(index['url'],headers={'Range':f'bytes={start}-{end}','User-Agent':'public-research-fetch'})
                with urllib.request.urlopen(req,timeout=90) as f:
                    assert f.status==206 and f.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/');data=f.read()
                for r in items:
                    offset=r['offset']-start;assert data[offset:offset+4]==b'PK\x03\x04';ns,es=struct.unpack_from('<HH',data,offset+26);p0=offset+30+ns+es;packed=data[p0:p0+r['compressed_bytes']];raw=zlib.decompress(packed,-15) if r['compress_type']==8 else packed;assert len(raw)==r['bytes'] and zlib.crc32(raw)&0xffffffff==r['crc32'];p=(base/r['name']).resolve();assert p.is_relative_to(base);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
                return len(items)
            except Exception:
                if attempt==3:raise
                time.sleep(attempt+1)
    print('Grouped ranges',len(groups),'remaining files',len(pending),flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        count=0
        for f in as_completed([pool.submit(grouped,g) for g in groups]):
            count+=f.result()
            if count//500!=(count-f.result())//500:print('grouped acquired',count,'/',len(pending),flush=True)
    records=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(one,r) for r in rows]):
            records.append(f.result())
            if len(records)%500==0:print('public acquired',len(records),'/',len(rows),flush=True)
    report={'source_url':index['url'],'official_page':'https://github.com/EricLee0224/PAD','license':'CC-BY-NC-SA-4.0','excluded_evaluation_designs':sorted(excluded),'categories':sorted({r['category'] for r in records}),'records':sorted(records,key=lambda r:r['path']),'photos':sum('/ground_truth/' not in r['path'] for r in records),'masks':sum('/ground_truth/' in r['path'] for r in records),'bytes':sum(r['bytes'] for r in records),'personal_data_submitted':False}
    (ROOT/'acquisition.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('ACQUIRED',report['photos'],'images',report['masks'],'masks',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:print(type(e).__name__,getattr(e,'code',''),flush=True);sys.exit(1)
