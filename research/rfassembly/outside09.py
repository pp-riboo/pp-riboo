"""Collect new PIXIE, LAD real audit and unseen simulated assemblies. No segmentation/pose answers at inference."""
from decision09 import sealed9,predict9,serialize9
from references09 import ref_batch
from pair09 import reduce_pair
from align09 import observe
from field09 import *
from sources09 import *
def crop9(path,side=1.):
    rgb=cv2.imread(str(path))[:,:,::-1]
    h,w=rgb.shape[:2];r=int(min(h,w)*side/2)
    return cv2.resize(rgb[h//2-r:h//2+r,w//2-r:w//2+r],(384,384),interpolation=3)
def read_pix9(length=.68):
    sealed9()
    rows=read09(D9/'external-plan.json')['rows']
    hashes=read09(D9/'external-hashes.json')
    photos=[]
    for r,sha in zip(rows,hashes):
        p=D9/'photos'/(r['id']+'.jpg')
        assert sha09(p)==sha
        photos.append(crop9(p,length))
    assert len(photos)==106
    return photos,['pixie'+str(r['model']) for r in rows],rows
def lad9():
    sealed9()
    base=R/'external_v18'
    ledger=read09(base/'source/lad-acquisition.json')['records']
    records={r['path']:r['sha256'] for r in ledger}
    src=[];refs=[]
    for name,h in records.items():
        if '/real_photos/images/' not in name:continue
        p=base/name;label=(p.parent.parent/'labels'/p.with_suffix('.txt').name)
        assert sha09(p)==h and sha09(label)==records[label.relative_to(base).as_posix()]
        y=int(label.read_text().strip().split()[0])
        src.append(dict(file=p,fault=y,angle=p.stem.split('_')[-1],sha=h))
    assert len(src)==196 and len(set(r['sha'] for r in src))==196
    for ang in sorted({r['angle'] for r in src}):
        refs.extend(sorted([r for r in src if r['angle']==ang and not r['fault']],key=lambda r:r['sha'])[:3])
    cases=[r for r in sorted(src,key=lambda r:r['sha']) if r not in refs]
    assert len(refs)==12 and not {r['sha'] for r in refs}&{r['sha'] for r in cases}
    return [crop9(r['file']) for r in cases],[crop9(r['file']) for r in refs],cases
def sim9():
    sealed9();sc=source_dirs();images=[];rows=[]
    def read(z,name,flag):
        return cv2.imdecode(np.frombuffer(z.read(name),np.uint8),flag)
    with zipfile.ZipFile(arc) as z:
        for cat in ['Cat','Gorilla']:
            for kind in ['good','Missing']:
                prefix=sc[cat]+f'test/{kind}/'
                for item in sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith('.png')):
                    a=read(z,item,cv2.IMREAD_COLOR)[:,:,::-1]
                    assert a.shape==(800,800,3)
                    images.append(cv2.resize(a,(384,384),interpolation=3))
                    mask=np.zeros((384,384),np.uint8)
                    if kind!='good':
                        tag=Path(item).stem
                        gt=read(z,sc[cat]+f'ground_truth/Missing/{tag}_mask.png',cv2.IMREAD_GRAYSCALE)
                        mask=cv2.resize(np.uint8(gt>0)*255,(384,384),interpolation=3)
                    rows.append(dict(cat=cat,label=int(kind!='good'),mask=mask))
    return images,[r['cat'] for r in rows],rows
@torch.no_grad()
def run_extra(net,head,occ,name,images,groups):
    if not (D9/f'visible-{name}.npz').exists():
        obs=observe(net,head,images)
        cover=screen(occ,obs)
        if name.startswith('pix'):
            # No component IDs in the official OBJ. Skip the optional integer ID raster,
            # which would otherwise try scattering an int32 placeholder into an int64 buffer.
            layers=obs.new_zeros((len(obs),2,4,96,96))
            poses=obs.new_zeros((len(obs),2,6));scores=obs.new_zeros((len(obs),2))
            for cat in sorted(set(groups)):
                ix=[i for i,k in enumerate(groups) if k==cat]
                model=VisibleViews(cat)
                model.instance=None
                layers[ix],poses[ix],scores[ix],unused=visible_fit(model,obs[ix],cover[ix])
                assert unused is None
            assert all(torch.isfinite(t).all() for t in (layers,poses,scores,obs,cover))
            with (D9/f'visible-{name}.npz').open('xb') as out:
                np.savez(out,obs=obs.half().cpu().numpy(),layers=layers.half().cpu().numpy(),p=poses.cpu().numpy(),
                         v=scores.cpu().numpy(),cover=cover.half().cpu().numpy(),ids=np.zeros((len(obs),96,96),'uint8'))
        else:pack9(name,obs,cover,groups)
    fields(net,name)
    print(name,len(images),'complete',flush=True)
@torch.no_grad()
def run_lad(net,head,occ):
    path=D9/'lad-open.npz'
    if path.exists():return
    images,refs,_=lad9()
    ref=observe(net,head,refs);o=observe(net,head,images);oc=screen(occ,o)
    layer,v,ids=ref_batch(ref,o,oc,np.ones((len(images),len(refs)),bool))
    x=torch.cat([observable9(net,*a) for a in zip(*(b.split(32) for b in (o,layer,v,oc)))])
    assert torch.isfinite(x).all()
    with path.open('xb') as f:np.savez(f,x=x.cpu().numpy().astype('f2'),layer=layer.cpu().numpy().astype('f2'),rank=ids.cpu().numpy())
    print('LAD',len(images),flush=True)
def prepare_outside():
    sealed9()
    net,head=load9();occ=load_oc()
    cv2.setNumThreads(1)
    for side,name in ((.68,'pixie'),(1.,'pixfull')):
        images,groups,rows=read_pix9(side)
        run_extra(net,head,occ,name,images,groups)
    run_lad(net,head,occ)
    images,groups,rows=sim9()
    run_extra(net,head,occ,'simheld',images,groups)
if __name__=='__main__':prepare_outside()
