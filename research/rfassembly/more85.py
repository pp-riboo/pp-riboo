"""Extra training/control captures from edited, currently added step geometry.
Retain a compatible stud attachment and reject detectable crossings. An accepted edit
is a controlled appearance test, not a guarantee of mechanical buildability."""
from phone85 import *
from bench84 import zone84
from render39 import assembly32,disorder39,transforms39,veil32,camera32,raster32,optics32,lighting37,jpg37,read09
from books37 import layout37
from concurrent.futures import ProcessPoolExecutor
from patch85 import TYPES
EXTRA=P/'v85/extra'
REC=dict(seed=850701,edits=['shift','rotate','replace','paint','covered'],
    plan='Max three proposed substitutions or attached movements per type, only if identified among exact newly placed parts. Paint changes appearance only. External cover is intact under an obstruction. Retain actual own-slot image support. No frame or geometry from phone evaluation roles. OMR edit rules adapted to registered 31146 geometry.',
    limit='No user photos. Direct CAD experiments do not guarantee physical connectivity, clutch or movement clearance. No claims for unknown official sets.')
def options85(g,rng):
    data=dict(part=g.rows)
    # Distinct seeds allow a nominal added part to compete with all prior parts.
    cases=defaultdict(list);seen=set()
    for j in range(3):
        try:edits=transforms39(data,int(rng.integers(1,2**31)))
        except (KeyError,ValueError,IndexError,AssertionError):continue
        for k,items in edits.items():
            for q in items:
                slot=q['slot']
                key=(k,slot,repr(q['after']))
                if key in seen or slot not in g.added:continue
                seen.add(key);cases[k].append(q)
        if all(cases[name]for name in REC['edits'][:3]):break
    for k in REC['edits'][3:]:cases[k]=[dict(slot=int(t))for t in g.added]
    return cases
def scene85(g,rng,k,proposals):
    for attempt in range(15):
        r,t,f=camera32(g,rng,rng.choice(['large','large','front','angled','back']))
        a=raster32(g,r,t,f)
        cnt=np.bincount(a.ids.ravel(),minlength=g.count+1)
        visible=[x for x in proposals if cnt[x['slot']]>=60]
        if not visible:continue
        choice=visible[rng.integers(len(visible))];n=choice['slot']
        if k=='covered':alt,b=g,a
        else:
            try:alt,b=disorder39(g,g.rows,a,r,t,f,k,choice,rng)
            except (AssertionError,ValueError,KeyError):continue
        seed=int(rng.integers(1,2**31-1))
        fn=(lambda q,v:optics32(q,v,seed))if rng.random()<.45 else (lambda q,v:lighting37(q,r,t,None,v.face,seed))
        x=fn(g,a);y=fn(alt,b)
        target=a.ids==n
        if k=='covered':
            oc=veil32(a,y.copy(),y,target,rng.choice(['external_partial','occluded_control']),rng)>0
            if (oc&target).sum()<.15*target.sum():continue
        quality=int(rng.integers(62,99));x=jpg37(x,quality);y=jpg37(y,quality)
        if ((np.max(abs(x.astype('i2')-y.astype('i2')),2)>10)&target).sum()<max(19,.12*target.sum()):continue
        return np.stack([x,y]),target,n
def extra85(key):
    z=zone84(key);assert z in ['train','dev']
    path=EXTRA/z/(key+'.npz')
    if path.is_file():
        with np.load(path,allow_pickle=False)as h:return key,filehash(path),h['classes'].tolist()
    seed=REC['seed']+stages84().index(key)*115
    rng=np.random.default_rng(seed)
    rows=layout37(key)['rows']
    entry=shape84(key)
    g=assembly32(dict(part=rows));g.rows=rows
    g.added=entry.added[~entry.skip]
    assert [q['part']for q in rows]==entry.design[1:]
    cases=options85(g,rng)if len(g.added)else{}
    trials=[]
    for k in REC['edits']:
        if not cases.get(k):continue
        for _ in range(6 if k in REC['edits'][:3]else 3):
            pair=scene85(g,rng,k,cases[k])
            if pair is not None:trials.append((k,pair))
    cell=Phone85()
    records=[]
    for label,(images,aim,slot)in trials:
        frames=[];overlap=[]
        for image in images:
            q,ids=cell.raw(key,image)
            overlap.append(iou84(aim,ids[0]==slot));frames.append(q)
        sample={n:np.stack([f[n]for f in frames])for n in frames[0]}
        sample.update(iou=np.float32(overlap),target=np.int32(np.where(entry.added==slot)[0][0]),slot=np.int32(slot),
                   skip=entry.skip,classes=np.int32(TYPES.index(label)),area=np.int32(aim.sum()))
        records.append(sample)
    out={k:np.stack([x[k]for x in records])for k in records[0]}if records else dict(classes=np.empty(0,'i'))
    return key,save82(path,out),out['classes'].tolist()
def generate85():
    init82();thread85()
    json84(EXTRA/'method.json',dict(plan=REC,src=src('more85','phone85','alternatives39','bench84'),scope=filehash(M/'rehearsal/protocol.json')))
    tic=time.time()
    with ProcessPoolExecutor(3,initializer=init82)as executor:
        for z in ['dev','train']:
            keys=[k for k in stages84()if zone84(k)==z]
            agg=Counter();items={}
            for k,digest,n in executor.map(extra85,keys):
                items[k]=digest;agg.update(TYPES[i]for i in n)
                if len(items)%12==0:print(z,len(items),dict(agg),int(time.time()-tic),'s',flush=True)
            json84(EXTRA/z/'index.json',dict(code=filehash(EXTRA/'method.json'),entries=items,stats=dict(agg)))
            print('completed',z,dict(agg),flush=True)
def extra_pairs85(z):
    assert z in ('train','dev')
    for key,h in rd(EXTRA/z/'index.json')['entries'].items():
        loaded=load30(EXTRA/z/(key+'.npz'),h)
        for i,label in enumerate(loaded['classes']):
            yield key,{k:d[i]for k,d in loaded.items()}
if __name__=='__main__':generate85()
