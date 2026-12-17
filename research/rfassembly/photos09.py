"""Independent RGB images, evaluation only. Exclude prior version file lists and content hashes."""
from sources09 import *
from PIL import Image,ImageOps
import io,urllib.request,sys,re,time
ROOT=R/'external_v18/source'
def selection():
    idx=read09(ROOT/'PIXIE-dataset-tree.json')
    assert idx['sha']=='86a3ca0ada507a52fa5879296fd5e4aa4d3fe9cf'
    plan=read09(R/'assembly_real_v57/external-plan.json')
    prior=set()
    for f in plan['checked_prior_lists']+['assembly_real_v57/external-plan.json']:
        prior.update(re.findall(r'IMG_\d+\.JPG',(R/f).read_text()))
    excluded={entry[1] for entry in read09(P/'v05/pixie.json')}
    excluded.update(r['blob'] for f in ['fresh','pixie'] for r in read09(P/f'v08/{f}.json')['rows'])
    blobs={t['path'].split('/')[-1]:t['sha'] for t in idx['tree'] if '/data/' in t['path'] and t['path'].endswith('.JPG')}
    excluded.update(blobs[k] for k in prior if k in blobs)
    rows={}
    for t in idx['tree']:
        m=re.fullmatch(r'dataset/model([234])/data/([a-z_]+)\d+/IMG_\d+\.JPG',t['path'])
        if not m or t['sha'] in excluded or t['path'].split('/')[-1] in prior:continue
        cat=m[2].strip('_')
        if cat not in {'assembly_mistake','assembly_mistake_with_clutter','color','clutter'}:continue
        key=(m[1],'clutter' in cat,'mistake' in cat)
        rows.setdefault(key,[]).append(t)
    sel=[]
    for model in ['2','3','4']:
        for bg in [False,True]:
            sides=[sorted(rows[model,bg,e],key=lambda t:t['sha']) for e in (False,True)]
            count=min(12,*[len(x) for x in sides])
            for err,u in enumerate(sides):
                for v in u[:count]:
                    sel.append(dict(model=int(model),clutter=bg,fault=err,src=v['path'],blob=v['sha'],bytes=v['size']))
    assert len(sel)==len(set(r['blob'] for r in sel)) and not excluded.intersection(r['blob'] for r in sel)
    assert sum(r['bytes'] for r in sel)<360_000_000
    sel.sort(key=lambda r:r['blob'])
    for j,r in enumerate(sel):r['id']=f'photo{j:03}'
    return dict(commit=idx['sha'],license='CC BY 4.0',use='evaluation only; RGB, canonical fully assembled mesh only',rows=sel)
def main():
    p=D9/'external-plan.json'
    planned=selection()
    if p.exists():assert read09(p)==planned
    else:save09(p,planned)
    print(len(planned['rows']),sum(r['bytes'] for r in planned['rows']),flush=True)
    if '--plan' in sys.argv:return
    folder=D9/'photos';folder.mkdir(exist_ok=True)
    def download(row):
        dest=folder/(row['id']+'.jpg')
        if not dest.exists():
            for retry in range(4):
                try:
                    url='https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/'+planned['commit']+'/'+row['src']
                    with urllib.request.urlopen(url,timeout=60) as f:payload=f.read(row['bytes']+1)
                    assert len(payload)==row['bytes'] and hashlib.sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()==row['blob']
                    im=ImageOps.exif_transpose(Image.open(io.BytesIO(payload))).convert('RGB')
                    im.thumbnail((1440,1440));im.info.clear()
                    with dest.open('xb') as f:im.save(f,format='JPEG',quality=97)
                    break
                except urllib.error.URLError as e:
                    if retry==3:raise
                    time.sleep(1+retry)
        with Image.open(dest) as im:
            assert not im.getexif()
            im.verify()
        return sha09(dest)
    try:
        with ThreadPoolExecutor(4) as pool:
            hashes=[]
            for i,h in enumerate(pool.map(download,planned['rows'])):
                hashes.append(h)
                if (i+1)%25==0:print('verified',i+1,flush=True)
        assert len(set(hashes))==len(hashes)
        path=D9/'external-hashes.json'
        if not path.exists():save09(path,hashes)
        else:assert read09(path)==hashes
    except urllib.error.URLError as e:
        print(type(e).__name__,getattr(e,'code',''));sys.exit(1)
if __name__=='__main__':main()
