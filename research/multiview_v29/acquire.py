"""Anonymous official range downloads. Previous object roles remain fixed."""
import json,hashlib,urllib.request,struct,zlib,time,sys
sys.excepthook=lambda t,v,b:print('Public acquisition failed:',t.__name__)
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2]; AREA=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def main():
    d=read(ROOT/'research/alignment_v19/source/mobilebrick-index.json');idx={r['name']:r for r in d['rows']}
    roles={}; existing={}
    for version in ('alignment_v19','alignment_v20','alignment_v22'):
        base=ROOT/'research'/version
        for p in (base/'public/mobilebrick').glob('*/**/image/*.jpg'):
            existing[p.relative_to(base/'public/mobilebrick').as_posix()]=p.relative_to(ROOT).as_posix()
        selection=read(base/'source/selection.json')
        for s,role in selection['sequences'].items():
            if s in roles:assert roles[s]==role
            roles[s]=role
    groups={}
    for name in idx:
        if '/image/' in name and name.endswith('.jpg'):groups.setdefault('/'.join(name.split('/')[:2]),[]).append(name)
    selection=[];sequence_roles={}; supports={}
    for role,count in [('train',12),('dev',4),('external',8)]:
        eligible=[s for s in roles if roles[s]==role and len([n for n in groups[s] if n not in existing])>=4]
        eligible.sort(key=lambda s:sha(('v29/'+s).encode()))
        for s in eligible[:count]:
            sequence_roles[s]=role
            normals=sorted([n for n in groups[s] if n in existing]);support_ids=sorted(set(round(i*(len(normals)-1)/7) for i in range(8)))
            supports[s]=[existing[normals[i]] for i in support_ids]
            names=sorted([n for n in groups[s] if n not in existing]);ids=sorted(set(round(i*(len(names)-1)/3) for i in range(4)))
            for i in ids:selection.append({**idx[names[i]],'sequence':s,'split':role})
    selection_path=AREA/'source/selection.json'
    plan=dict(files=selection,sequences=sequence_roles,supports=supports,url=d['url'],selection_rule='SHA256(v29/sequence), fixed roles; four uniform previously undownloaded frames',scope='New frames of existing sequences; held objects excluded from training, but already used by earlier alignment benchmarks. No missing annotations. Reference-consistency proxy only.')
    if selection_path.exists():assert read(selection_path)==plan
    else:write(selection_path,plan)
    def fetch(r):
        p=AREA/'public/mobilebrick'/r['name'];p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            start=r['offset'];end=start+30+len(r['name'].encode())+65536+r['compressed']
            for attempt in range(3):
                try:
                    req=urllib.request.Request(d['url'],headers={'Range':f'bytes={start}-{end}'})
                    with urllib.request.urlopen(req,timeout=45) as f:
                        assert f.status==206 and f.headers['Content-Range'].startswith(f'bytes {start}-{end}/');chunk=f.read(end-start+1)
                    assert chunk[:4]==b'PK\x03\x04';n,e=struct.unpack_from('<HH',chunk,26);packed=chunk[30+n+e:30+n+e+r['compressed']]
                    b=packed if r['compression']==0 else zlib.decompress(packed,-15)
                    assert len(b)==r['size'] and zlib.crc32(b)&0xffffffff==r['crc'];p.write_bytes(b);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(1)
        b=p.read_bytes();assert zlib.crc32(b)&0xffffffff==r['crc']
        return dict(image=p.relative_to(ROOT).as_posix(),sha256=sha(b),bytes=len(b),category='MB:'+r['sequence'],split=r['split'],source='public_real_MobileBrick_reference_consistency',label=0,mask='',references=supports[r['sequence']],new_download=True)
    records=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for job in as_completed([pool.submit(fetch,r) for r in selection]):
            records.append(job.result())
            if len(records)%16==0:print('Acquired',len(records),'/',len(selection),flush=True)
    records.sort(key=lambda r:r['image']);write(AREA/'source/acquisition.json',dict(records=records,bytes=sum(r['bytes'] for r in records),uploads=False,selection_sha256=sha(selection_path.read_bytes())))
    print('New public photographs',len(records),'bytes',sum(r['bytes'] for r in records),flush=True)
if __name__=='__main__':main()
