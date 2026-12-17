"""Paired 3-D observations. Complete split inventory and design before training.
All inputs originate in the versioned OMR catalogue. The detector consumes single RGBs.
"""
from render39 import *
from pathlib import Path
import os,hashlib,io,zipfile,json
from concurrent.futures import ProcessPoolExecutor
WORLD=P/'v82'
RULE=WORLD/'design.json'
SPLITS=['train','dev','test']
KINDS=['missing','shift','rotate','replace','paint','covered']
NTRAIN=[1000,700,300,170,130,200]
LIMITS=dict(train=NTRAIN,dev=[45,32,22,13,10,26],test=[97,66,43,22,25,47])
SEED=8206741
def digest82(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def init82():
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
def schedule82(z):
    rng=np.random.default_rng(SEED+SPLITS.index(z)*100000)
    group=choices39()[z]
    moves=[readmoves39(z,i)for i in range(len(group))]
    tasks=[[]for r in group]
    for kind,total in zip(KINDS,LIMITS[z],strict=True):
        ids=[i for i in range(len(group))if kind not in moves[i] or moves[i][kind]]
        assert ids
        # Cover every available model before allocating repeated views.
        order=[]
        while len(order)<total:
            order.extend(rng.permutation(ids).tolist())
        for ix,i in enumerate(order[:total]):
            seed=int(rng.integers(0,2**32-1))
            tasks[i].append([kind,seed])
    assert all(tasks)and sum(map(len,tasks))==sum(LIMITS[z])
    return tasks
def design82():
    sets=choices39()
    return dict(seed=SEED,roles={s:[r['geometry']for r in sets[s]]for s in SPLITS},quotas=LIMITS,kinds=KINDS,
        part_index=sha09(RANK39),edits={s:sha09(ALT39/(s+'.json'))for s in SPLITS},
        sources=codes24('pairs82 render39 draw32 sequence37 reserve39 alternatives39 extra35'),
        protocol='Reuse locked OMR v39 family IDs and geometry. New cameras and paired edits, no new product claim. Test is historical regression on new views. No test targets to predictors. A unit is a nominal/control pair. Count independent assemblies separately. OMR build steps, not official instructions.',
        truth='nominal and observed instance ID maps, pose, part instance, LDraw coordinates in indexed catalogue, visibility, occlusion, changed pixels and substitutions. Covered = still present behind an obstruction. Fully hidden is not missing. Physical validity limited to connector and intersection checks for moves. Color randomization is appearance augmentation.',
        schedule={s:schedule82(s)for s in SPLITS})
def save82(path,content):
    assert path.resolve()==path and path.is_relative_to(P) and path.relative_to(P).parts[0] in ('v82','v83','v84','v85','v86','v87','v88')
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.is_file():
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=2)as handle:
            for k,v in content.items():
                raw=io.BytesIO();np.save(raw,v,allow_pickle=False)
                handle.writestr(k+'.npy',raw.getvalue())
    with np.load(path,allow_pickle=False)as d:
        assert set(d.files)==set(content)
        for k,v in content.items():assert np.array_equal(d[k],v)and np.isfinite(v).all()
    return sha09(path)
def home82(z,i):
    assert z in SPLITS and 0<=i<1000
    return WORLD/'pairs'/z/('%04d'%i)
def change82(g,row,ref,r,t,f,kind,option,rng):
    if kind=='covered':return g,ref
    return disorder39(g,row['part'],ref,r,t,f,kind,option,rng)
def stable_parts82(parts):
    pairs=bonds39(parts)
    top=set(b for a,b,*_ in pairs)
    below=set(a for a,b,*_ in pairs)
    return top-below
def focus82(kind,actions,areas,g,safe,mode,rng):
    if kind in actions:
        items=actions[kind]
    else:
        items=[dict(slot=i)for i in range(1,len(areas))if areas[i]>=30]
    if not items:return None
    good=[q for q in items if areas[q['slot']]>=30]
    if not good:return None
    def quality(q):
        n=q['slot'];area=int(areas[n])
        same=(np.linalg.norm(g.palette[1:]-g.palette[n],axis=1)<28.)&(areas[1:]>18)
        bonus=.64*float(n in safe) if kind=='missing'else 0.
        if mode=='small':bonus-=abs(np.log(area/127.))
        elif mode=='partial':bonus-=abs(np.log(area/460.))
        elif mode=='similar':bonus+=.38*np.log1p(same.sum())
        else:bonus+=min(1.,area/160.)
        return bonus+rng.uniform(-.65,.65)
    return max(good,key=quality)
def pair82(original,row,key,actions,safe):
    kind,seed=key
    rng=np.random.default_rng(seed)
    mode=str(rng.choice(['small','small','similar','partial','partial','ordinary','wide']))
    styles=['front','large','large','angled','front','interior','back','clipped']
    for attempt in range(16):
        proj=str(rng.choice(styles+(['distant'] if mode=='small'else [])))
        g=NS(**vars(original))
        if mode=='similar'or rng.random()<.18:
            g.palette=palette25(NS(rgb=original.palette),rng,2 if mode=='similar'else 1)
            g.color=g.palette[g.owner]
        r,t,f=camera32(g,rng,proj)
        a=raster32(g,r,t,f)
        area=np.bincount(a.ids.ravel(),minlength=g.count+1)
        edit=focus82(kind,actions,area,g,safe,mode,rng)
        if edit is None:continue
        n=edit['slot']
        try:actual,b=change82(g,row,a,r,t,f,kind,edit,rng)
        except AssertionError as exc:
            if str(exc):raise
            continue
        before=a.ids==n
        if kind=='missing':assert not (b.ids==n).any() and np.array_equal(a.ids[~before],b.ids[~before])
        seedlight=int(rng.integers(10,2**31-1))
        style='cast'if rng.random()<.54 else 'optical'
        def take(geom,info):
            if style=='cast':return lighting37(geom,r,t,None,info.face,seedlight)
            return optics32(geom,info,seedlight)
        x=take(g,a)
        y=x.copy()if kind=='covered'else take(actual,b)
        if rng.random()<.62:surroundings35(x,y,a,b,rng)
        cover=np.zeros_like(a.ids,bool)
        if kind=='covered':
            # Compare unobstructed to obstructed intact, never create pseudo-missing truth.
            assert np.array_equal(x,y)
            cover=veil32(a,y.copy(),y,before,'occluded_control'if rng.random()<.5 else 'center_partial',rng)>0
            if not (cover&before).any():continue
        elif mode=='partial'or rng.random()<.15:
            cover=veil32(a,x,y,before,'external_partial',rng)>0
        common=np.zeros_like(cover)if kind=='covered'else cover
        quality=int(rng.integers(57,98))
        x,y=jpg37(x,quality),jpg37(y,quality)
        diff=np.max(np.abs(x.astype('i2')-y.astype('i2')),axis=2)
        visible=before&~cover
        evidence=visible&(diff>=8)&(kind!='covered')
        count=int(visible.sum());sig=int(evidence.sum())
        if kind!='covered'and (count<24 or sig<max(10,.08*count)):continue
        if np.array_equal(x,y):continue
        # The second label channel represents pixels now occupied by a moved part.
        q=drift35(r,t,f,rng)
        label=dict(slot=n,kind=kind,mode=mode,camera_mode=proj,style=style,seed=seed,attempt=attempt,
            design=g.design[n],after=edit.get('after'),rgb_after=actual.palette[n].tolist()if kind=='paint'else None,
            before=int(before.sum()),visible=count,signal=sig,measurable=kind!='covered',
            small=count<256,partial=bool(0<count<.60*before.sum()),supported=n in safe,
            similar=int(((np.linalg.norm(g.palette[1:]-g.palette[n],axis=1)<28.)&(area[1:]>18)).sum())>1)
        raw=dict(image=np.stack([x,y]),truth=a.ids,observed=np.stack([np.where(common,0,a.ids),np.where(cover,0,b.ids)]),
            cover=np.packbits(cover,axis=1),delta=np.packbits(evidence,axis=1),blocked=np.packbits((b.ids==n)&~before,axis=1),
            ref_color=g.palette,camera=r,offset=t,lens=f,perturbed=q[0],moved=q[1],initial=q[2])
        return raw,label
    return None
@lru_cache(1)
def recipe82():
    d=read09(RULE)
    assert d['sources']==codes24('pairs82 render39 draw32 sequence37 reserve39 alternatives39 extra35')
    return d
def do82(job):
    z,i=job;row=choices39()[z][i];recipe=recipe82();target=home82(z,i)
    assert recipe['roles'][z][i]==row['geometry']
    m=target/'sealed.json'
    if not m.is_file():
        g=assembly32(row);safe=stable_parts82(row['part'])
        edits=readmoves39(z,i);pairs=[];labels=[];miss=[]
        for entry in recipe['schedule'][z][i]:
            got=pair82(g,row,entry,edits,safe)
            if got is None:
                miss.append(entry);continue
            raw,truth=got;pairs.append(raw);labels.append(truth)
        assert pairs
        data={k:np.stack([v[k]for v in pairs])for k in pairs[0]}
        photos=data.pop('image').reshape(-1,384,384,3)
        perm=np.random.default_rng(SEED+66*i+SPLITS.index(z)).permutation(len(photos))
        content=save82(target/'rgb.npz',dict(rgb=photos[perm]))
        keys=save82(target/'truth.npz',dict(order=perm,**data))
        frozen_file(target/'truth.json',dict(labels=labels,maps=keys,unfilled=miss))
        frozen_file(m,dict(recipe=sha09(RULE),assembly=row['geometry'],omr=row['set'],stage=row['stage'],
            n=len(photos),photos=content,answers=sha09(target/'truth.json')))
    a=read09(m)
    assert a['recipe']==sha09(RULE)and a['assembly']==row['geometry']and a['photos']==sha09(target/'rgb.npz')and a['answers']==sha09(target/'truth.json')
    return i,a['n'],sha09(m)
def generate82(z,workers,count=None):
    assert z in SPLITS;init82()
    frozen_file(RULE,design82())
    n=len(choices39()[z])
    jobs=[(z,i)for i in range(n if count is None else min(count,n))]
    start=perf_counter();done=0;meta={}
    with ProcessPoolExecutor(workers,initializer=init82)as pool:
        for i,k,h in pool.map(do82,jobs,chunksize=1):
            done+=k;meta[str(i)]=h
            if i%15==0 or i==len(jobs)-1:print('render',z,i+1,'/',len(jobs),done,'RGB',round(perf_counter()-start,1),'s',flush=True)
    if len(meta)==n:
        frozen_file(WORLD/('initial-'+z+'.json'),dict(count=done,products=meta))
    print(z,'unfilled pairs',sum(LIMITS[z])-done//2,flush=True)
if __name__=='__main__':
    for z in sys.argv[1].split(','):generate82(z,int(sys.argv[2]),int(sys.argv[3])if len(sys.argv)>3 else None)
