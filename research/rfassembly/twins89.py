"""Same-angle paired removals for the existing offline comparator, training and development ONLY.
One correct assembly, two independent single omissions and an intact covered control.
No source photos or device identifiers. Full frame rasters stay in memory."""
from augment86 import init82,glare86,Phone85,load30,thread85
from more85 import optics32,lighting37,jpg37,veil32,camera32,iou84
from atlas84 import shape84,P,M,stages84,rd,src,json84,filehash
from bench84 import zone84,raster_scene84
import numpy as np,cv2,sys,io,time,itertools,os,hashlib
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
F=P/'v89/frames'
PARAM=dict(seed=891222,train=26,dev=16,minimum=58,attempts=14,
    recipe='Use v84 train/dev stage separation. Select two different visible added instances by physical identity. Prefer identical design and identical colour. Same camera and illumination for all four images. No two errors present simultaneously. The fourth image has all parts with an external occluder. Keep successful and failed mobile alignments. No AI output used to select the camera or fabricate a label.',
    images=['intact','slot A omitted','slot B omitted','intact but occluded'],
    hold='No existing hold stage, external or old independent pilot sample is input. No personal photographs.')
def save89(path,data):
    from atlas84 import new84
    assert path.resolve()==path and path.parent.parent==F and path.parent.name in ('train','dev')
    assert all(np.isfinite(v).all()for v in data.values())
    out=io.BytesIO();np.savez_compressed(out,**data)
    new84(path,out.getvalue())
    h=filehash(path)
    assert all(np.array_equal(data[k],v)for k,v in load30(path,h).items())
    return h
def split(k):
    x=rd(M/'rehearsal/protocol.json')['partition']
    r=[z for z in ['train','dev'] if k in x[z]]
    assert len(r)==1 and r[0]==zone84(k)
    return r[0]
def ready(k):
    entry=shape84(k)
    return bool(entry.count>2 and len(entry.added)>1 and not any(entry.skip))
def candidate(g,rng,s,i):
    for attempt in range(PARAM['attempts']):
        r,t,f=camera32(g,rng,rng.choice(['large','large','front','angled','back']))
        a=raster_scene84(g,r,t,f)
        area=np.bincount(a.ids.ravel(),minlength=g.count+1)
        choices=[int(n) for n in g.added if area[n]>=PARAM['minimum']]
        if len(choices)<2:continue
        pairs=list(itertools.combinations(choices,2))
        identity=lambda u: int(g.design[u[0]]==g.design[u[1]])
        same=lambda u: int(np.max(np.abs(g.palette[u[0]]-g.palette[u[1]]))<4)
        family=np.array([1+identity(x)*5+same(x)*2 for x in pairs],float)
        narrow=np.float64([1.5 if min(area[idx[0]],area[idx[1]])<435 else 1. for idx in pairs])
        weights=family*narrow;idx=list(pairs[int(rng.choice(len(pairs),p=weights/weights.sum()))])
        rng.shuffle(idx)
        b,c=[raster_scene84(g,r,t,f,[n])for n in idx]
        assert not (b.ids==idx[0]).any()and not(c.ids==idx[1]).any()
        seed=int(rng.integers(5,1<<30));mode=bool(rng.random()<.52)
        render=lambda x:optics32(g,x,seed)if mode else lighting37(g,r,t,None,x.face,seed)
        x,y,z=[render(v)for v in [a,b,c]]
        if any(((a.ids==n)&(np.max(np.abs(x.astype('i2')-img),axis=2)>11)).sum()<max(22,area[n]*.115)for n,img in zip(idx,[y,z])):continue
        target=a.ids==idx[0]
        oc=x.copy()
        mask=veil32(a,x.copy(),oc,target,'external_partial'if i%2 else 'occluded_control',rng)>0
        if (mask&target).sum()<.18*target.sum():continue
        quality=int(rng.integers(68,98));jseed=int(rng.integers(1,1<<30))
        cook=(lambda u:glare86(u,jseed,s))if i%3!=0 else (lambda u:jpg37(u,quality))
        photos=[np.ascontiguousarray(cook(img))for img in [x,y,z,oc]]
        if len({hashlib.sha256(im).digest()for im in photos})!=4:continue
        ix=np.asarray([np.where(g.added==v)[0][0]for v in idx],'i')
        return photos,a.ids,ix,area[g.added].astype('i'),[identity(idx),same(idx)]
    return None
def unit(k):
    s=split(k);assert ready(k)
    path=F/s/(k+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False)as d:
            meta=d['flags'] if 'flags'in d else []
            return k,filehash(path),len(meta),sum(int(v[0]) for v in meta),sum(int(v[1])for v in meta)
    g=shape84(k)
    rng=np.random.default_rng(PARAM['seed']+1753*stages84().index(k))
    eng=thread85()
    samples=[]
    for j in range(PARAM[s]):
        sample=candidate(g,rng,s,j)
        if not sample:continue
        photos,ids,ix,area,flags=sample
        v=[];loc=[]
        for q in photos:
            q0,proj=eng.raw(k,q);v.append(q0)
            loc.append([iou84(ids==n,proj[0]==n)for n in g.added])
        data={m:np.stack([u[m]for u in v])for m in v[0]}
        data.update(target=ix,area=area,flags=np.uint8(flags),iou=np.float32(loc),skip=g.skip)
        samples.append(data)
    pack={key:np.stack([s[key]for s in samples])for key in samples[0]}if samples else dict(target=np.zeros((0,2),'i'))
    return k,save89(path,pack),len(samples),sum(int(v['flags'][0]) for v in samples),sum(int(v['flags'][1])for v in samples)
def make(n):
    assert 1<=n<=5
    init82()
    groups={s:[k for k in rd(M/'rehearsal/protocol.json')['partition'][s] if ready(k)]for s in ('train','dev')}
    assert not set(groups['train'])&set(groups['dev'])and len(groups['train'])==45 and len(groups['dev'])==8
    json84(F/'protocol.json',dict(groups=groups,source=src('twins89','bench84','phone85','augment86'),params=PARAM,roles=filehash(M/'rehearsal/protocol.json')))
    t=time.monotonic()
    with ProcessPoolExecutor(n,initializer=init82)as pool:
        for s in ('train','dev'):
            table={};stats=Counter()
            for key,digest,count,twin,same in pool.map(unit,groups[s]):
                table[key]=digest
                stats.update(quartets=count,repeated=twin,same_color=same,frames=count*4)
                if len(table)%5==0:print(s,len(table),'steps',dict(stats),'seconds',round(time.monotonic()-t),flush=True)
            json84(F/s/'ready.json',dict(code=filehash(F/'protocol.json'),entries=table,stats=dict(stats)))
            print('done',s,len(table),dict(stats),'seconds',round(time.monotonic()-t),flush=True)
def stream(s):
    assert s in ('train','dev')
    plan=rd(F/'protocol.json')
    assert plan['source']==src('twins89','bench84','phone85','augment86')
    book=rd(F/s/'ready.json')
    assert book['code']==filehash(F/'protocol.json')and set(book['entries'])==set(plan['groups'][s])
    for k,dig in book['entries'].items():
        assert s==split(k)
        data=load30(F/s/(k+'.npz'),dig)
        for j in range(len(data['target'])):
            yield k,{f:d[j]for f,d in data.items()}
if __name__=='__main__':
    init82()
    if sys.argv[1]=='smoke':
        g=shape84('truck-40')
        assert split(g.name)=='train'
        trial=candidate(g,np.random.default_rng(189165),split(g.name),0)
        assert trial is not None
        xs,_,target,ar,flags=trial
        m=Phone85()
        arr=m.raw(g.name,xs[0])[0]
        print(len(xs),xs[0].shape,arr['x'].shape,target,flags,ar,flush=True)
    else:make(int(sys.argv[1]))
