"""Final untouched PIXIE RGB cohort. No ground-truth data is read or downloaded here."""
from more09 import plan_clutter,C9
from photos09 import ROOT,selection,Image,ImageOps,io,sys,re,urllib,time
from sources09 import *
F9=D9/'residual'
INDEX=read09(ROOT/'PIXIE-dataset-tree.json')
assert INDEX['sha']=='86a3ca0ada507a52fa5879296fd5e4aa4d3fe9cf'
BY_PATH={t['path']:t for t in INDEX['tree'] if t['type']=='blob'}
def prior_exclusions():
    history=read09(R/'assembly_real_v57/external-plan.json')
    names=set()
    for f in history['checked_prior_lists']+['assembly_real_v57/external-plan.json']:
        names.update(re.findall(r'IMG_\d+\.JPG',(R/f).read_text()))
    blobs={entry[1] for entry in read09(P/'v05/pixie.json')}
    blobs.update(r['blob'] for f in ['fresh','pixie'] for r in read09(P/f'v08/{f}.json')['rows'])
    for f in [selection(),plan_clutter()]:blobs.update(r['blob'] for r in f['rows'])
    return names,blobs
def final_plan():
    names,blobs=prior_exclusions()
    rows=[]
    for path,t in BY_PATH.items():
        m=re.fullmatch(r'dataset/model([1234])/data/([a-z_]+)\d+/IMG_\d+\.JPG',path)
        if not m or t['sha'] in blobs or path.split('/')[-1] in names:continue
        cat=m[2].strip('_')
        assert cat in {'assembly_mistake','assembly_mistake_with_clutter','color','clutter'}
        rows.append(dict(source=path,scenario=cat,model=int(m[1]),fault=int('mistake' in cat),blob=t['sha']))
    rows.sort(key=lambda x:x['blob'])
    for j,r in enumerate(rows):r['id']=f'final{j:03}'
    assert len(rows)==len(set(r['blob'] for r in rows))==60
    assert sum(BY_PATH[r['source']]['size'] for r in rows)<250000000
    return dict(source=INDEX['sha'],rows=rows,policy='Evaluation only, CC BY 4.0. All leftover RGBs in the project manifest, grouped by scenario. Products recur. No confidence tuning or method selection. No state geometry or pose read during inference.')
def retrieve9(key,limit):
    row=BY_PATH[key];length=row['size']
    assert length<=limit and re.fullmatch(r'[a-zA-Z0-9._/]+',key) and '..' not in key
    for i in range(5):
        try:
            with urllib.request.urlopen('https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/'+INDEX['sha']+'/'+key,timeout=60) as f:
                raw=f.read(length+1)
            assert len(raw)==length and hashlib.sha1(f'blob {length}\0'.encode()+raw).hexdigest()==row['sha']
            return raw
        except (urllib.error.URLError,TimeoutError) as e:
            if i==4:raise RuntimeError('anonymous retrieval failed: '+type(e).__name__) from None
            time.sleep(1+i)
def acquire_final():
    F9.mkdir(exist_ok=True)
    plan=final_plan()
    p=F9/'cohort.json'
    if p.exists():assert read09(p)==plan
    else:save09(p,plan)
    print('evaluation only',Counter((r['model'],r['scenario']) for r in plan['rows']),flush=True)
    if '--plan' in sys.argv:return
    def one(r):
        path=F9/(r['id']+'.jpg')
        if not path.exists():
            blob=retrieve9(r['source'],10000000)
            with Image.open(io.BytesIO(blob),formats=['JPEG']) as im:
                frame=ImageOps.exif_transpose(im).convert('RGB')
                frame.thumbnail((1440,1440));frame.info.clear()
                with path.open('xb') as f:frame.save(f,format='JPEG',quality=97)
        with Image.open(path) as im:
            assert not im.getexif() and im.mode=='RGB'
            im.verify()
        return sha09(path)
    with ThreadPoolExecutor(4) as pool:
        hashes=[]
        for j,h in enumerate(pool.map(one,plan['rows'])):
            hashes.append(h)
            if not (j+1)%15:print('checked',j+1,flush=True)
    assert len(set(hashes))==60 and not set(hashes)&set(read09(D9/'external-hashes.json')+read09(C9/'hashes.json'))
    p=F9/'hashes.json'
    if not p.exists():save09(p,hashes)
    else:assert read09(p)==hashes
if __name__=='__main__':acquire_final()
