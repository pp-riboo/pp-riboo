"""Independent additional RGBs with clutter. Exclude prior manifests; check Git blob and strip metadata."""
from photos09 import *
C9=D9/'clutter'
C9.mkdir(parents=True,exist_ok=True)
def plan_clutter():
    idx=read09(ROOT/'PIXIE-dataset-tree.json')
    archive=read09(R/'assembly_real_v57/external-plan.json')
    prior=set()
    for f in archive['checked_prior_lists']+['assembly_real_v57/external-plan.json']:
        prior.update(re.findall(r'IMG_\d+\.JPG',(R/f).read_text()))
    old=read09(D9/'external-plan.json')
    assert old==selection() and old['commit']==idx['sha']
    original={r[1] for r in read09(P/'v05/pixie.json')}
    original|={r['blob'] for f in ['fresh','pixie'] for r in read09(P/f'v08/{f}.json')['rows']}
    original|={r['blob'] for r in old['rows']}
    chosen=[]
    for n in (2,3,4):
        sets=[[],[]]
        for r in idx['tree']:
            m=re.fullmatch(fr'dataset/model{n}/data/(assembly_mistake_with_clutter|clutter)_?\d+/IMG_\d+\.JPG',r['path'])
            if m and r['sha'] not in original and r['path'].split('/')[-1] not in prior:
                sets[int(m[1]!='clutter')].append(r)
        size=min(map(len,sets))
        for label,a in enumerate(sets):
            for r in sorted(a,key=lambda t:t['sha'])[:size]:
                chosen.append(dict(blob=r['sha'],source=r['path'],n=n,nbytes=r['size'],fault=label))
    chosen.sort(key=lambda r:r['blob'])
    for j,r in enumerate(chosen):r['id']=f'clutter{j:03}'
    assert len(chosen)==len(set(r['blob'] for r in chosen))==64
    assert sum(r['nbytes'] for r in chosen)<230_000_000
    return dict(commit=idx['sha'],license='CC BY 4.0',test_only=True,protocol=sha09(A/'clutterplan09.json'),rows=chosen)
def acquire():
    p=C9/'rgb-plan.json'
    plan=plan_clutter()
    if not p.exists():save09(p,plan)
    else:assert read09(p)==plan
    rows=plan['rows']
    print('planned',len(rows),sum(r['nbytes'] for r in rows),flush=True)
    if '--plan' in sys.argv:return
    def one(row):
        path=C9/(row['id']+'.jpg')
        if not path.exists():
            for retry in range(4):
                try:
                    url='https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/'+plan['commit']+'/'+row['source']
                    with urllib.request.urlopen(url,timeout=60) as f:data=f.read(row['nbytes']+1)
                    assert len(data)==row['nbytes'] and hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==row['blob']
                    img=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
                    img.thumbnail((1440,1440));img.info.clear()
                    with path.open('xb') as f:img.save(f,format='JPEG',quality=97)
                    break
                except urllib.error.URLError as e:
                    if retry==3:raise RuntimeError('anonymous public RGB fetch failed: '+type(e).__name__) from None
                    time.sleep(retry+1)
        with Image.open(path) as img:
            assert not img.getexif();img.verify()
        return sha09(path)
    with ThreadPoolExecutor(max_workers=4) as pool:hashes=list(pool.map(one,rows))
    assert len(set(hashes))==64 and not set(hashes)&set(read09(D9/'external-hashes.json'))
    dest=C9/'hashes.json'
    if not dest.exists():save09(dest,hashes)
    else:assert read09(dest)==hashes
    print('verified',len(hashes),flush=True)
if __name__=='__main__':acquire()
