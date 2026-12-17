"""Evaluate framing by actual pixel differences on independent perturbed renderings.
The camera selector knows only the requested stage and its newly installed parts.
"""
from view40 import *
from sequence37 import lighting37,jpg37
EVAL40=S40/'exposure'
DESIGN40=EVAL40/'policy.json'
COMPLETE40=EVAL40/'complete.json'
GEOM40=S40/'visibility.json'
PREDICTED40=S40/'model-output.json'
POLICY_TEST40=dict(seed=4045487,angles=['standard','first','after_standard'],repeat=2,
    reason='Do not point the camera using the identity of a simulated error. All added pieces of the declared stage get the same planned direction. Compare actual one-slot deletion after independent rendering with camera perturbations. Fit at 164, check 384 after JPEG, random lighting, lens and framing noise.',
    summary='All 466 affected locations across additions and later joins, and the first placement of each of 270 unique slots. Five one-piece steps have no supported removal. Denominators include visually invisible parts in the other steps.',
    inspection='Choose one added part per eligible stage by seed before any visibility computation. For one image with a fixed camera and two recommended alternatives, generate a clean and one-removed version. Do not pass the actual pose or deletion location to the checker. This test is synthetic.')
def registration40():
    assert read09(POLICY40)==design40()
    return dict(policy=POLICY_TEST40,prior=sha09(FINAL40),checks=codes24('trial40 view40 books37 sequence37 peeling35'))
def compose40(g,r,t,m,face,seed,quality):
    return jpg37(lighting37(g,r,t,None,face,seed),quality)
def trialstage40(stage,n,plan):
    g=model37(stage)
    seed=POLICY_TEST40['seed']+n*131
    selected=int(np.random.default_rng(seed).choice(g.added))
    modes=POLICY_TEST40['angles']
    record=[];pics=[];indexed=[];flags=[]
    for case in range(POLICY_TEST40['repeat']):
        rng=np.random.default_rng(seed+3+19*case)
        az=float(rng.uniform(-9.,9.));el=float(rng.uniform(-7.,7.));roll=float(rng.uniform(-10.,10.))
        focal=float(rng.uniform(1.6,4.3));radius=float(rng.uniform(.58,.81))
        cx,cy=rng.uniform(-.12,.12,2)
        quality=int(rng.integers(61,94));light=int(rng.integers(2000,2**30))
        for name in modes:
            choice=0 if name=='standard'else plan[name]
            aa,bb=VIEWS40[choice]
            r,t,f=camera40(g,aa+az,bb+el,roll,focal,radius,cx,cy)
            q=layers35(g,r,t,f)
            visible=q.ids[0]
            fg=q.face[0];second=q.face[1]
            normal=compose40(g,r,t,q,fg,light,quality)
            # Ignore the absolute identity in every forward pass; keep true visibility only in the evaluation side.
            for i in map(int,g.added):
                area=visible==i
                pixels=int(area.sum())
                r0=g.rows[i-1]
                remove=g.count>1
                if remove and pixels:
                    gone=np.where(area,second,fg)
                    other=compose40(g,r,t,q,gone,light,quality)
                    delta=np.abs(normal.astype('i2')-other.astype('i2')).max(2)
                    strength=int((area&(delta>=8)).sum())
                else:
                    other=normal;strength=0
                possible=remove and pixels>=24 and strength>=10
                result=dict(index=n,stage=stage,slot=i,uid=r0['uid'],first_placement=r0['key']==stage,angle=name,trial=case,camera=choice,
                    exposed=pixels,difference=strength,detectable=possible,strong=possible and strength>=80,eligible=remove,proxy=r0['source']=='proxy')
                record.append(result)
                if i==selected and case==0 and remove:
                    pics.extend([normal,other]);indexed.append(result);flags.append(np.packbits(area,axis=1))
    if g.count<=1:return record,None,None
    assert len(pics)==6
    order=np.random.default_rng(seed+79).permutation(6)
    return record,np.stack(pics)[order],dict(targets=indexed,permute=order.tolist(),masks=np.stack(flags))
def prepare40():
    cv2.setNumThreads(1)
    frozen_file(DESIGN40,registration40())
    steps=read09(FINAL40)['stages'];manifest={};tic=perf_counter();photographs=0
    for j,key in enumerate(book37('build')):
        root=EVAL40/key;file=root/'ready.json'
        if not file.exists():
            rows,pics,info=trialstage40(key,j,steps[key]['choice'])
            recorded=None;answer=None
            if pics is not None:
                recorded=save30(root/'rgb.npz',dict(pictures=pics),S40)
                mask=save30(root/'regions.npz',dict(masks=info.pop('masks')),S40)
                frozen_file(root/'withheld.json',dict(**info,mask=mask))
                answer=sha09(root/'withheld.json')
            frozen_file(root/'geometry.json',dict(items=rows))
            frozen_file(file,dict(geometry=sha09(root/'geometry.json'),images=recorded,private=answer,method=sha09(DESIGN40)))
        v=read09(file)
        assert v['method']==sha09(DESIGN40)and v['geometry']==sha09(root/'geometry.json')
        if v['images']is not None:
            assert v['images']==sha09(root/'rgb.npz')and v['private']==sha09(root/'withheld.json')
            photographs+=6
        manifest[key]=sha09(file)
        if j==0 or(j+1)%12==0:print('view check',j+1,photographs,'frames',int(perf_counter()-tic),'s',flush=True)
    assert photographs==546
    frozen_file(COMPLETE40,dict(registered=sha09(DESIGN40),stages=manifest,photos=photographs))
def measured40(keys):
    def count(k):return sum(bool(q[k])for q in keys)
    return dict(n=len(keys),visible=count('detectable'),larger=count('strong'),zero=sum(v['exposed']==0 for v in keys),
        median=round(float(np.median([q['exposed']for q in keys])),2))
def geometry40():
    doc=read09(COMPLETE40);combined=[]
    assert read09(DESIGN40)==registration40()
    for key,h in doc['stages'].items():
        path=EVAL40/key
        v=read09(path/'ready.json')
        assert h==sha09(path/'ready.json')and v['geometry']==sha09(path/'geometry.json')
        combined.extend(read09(path/'geometry.json')['items'])
    modes=POLICY_TEST40['angles']
    assert len(combined)==466*len(modes)*POLICY_TEST40['repeat']
    for name in modes:
        first=[r for r in combined if r['first_placement']and r['angle']==name and r['trial']==0]
        assert len(first)==270 and len({r['uid']for r in first})==270
    summaries={}
    for branch in ['all','initial','joined','without_proxy']:
        block=[r for r in combined if r['eligible']and (branch=='all'or branch=='initial'and r['first_placement']or
                branch=='joined'and not r['first_placement']or branch=='without_proxy'and not r['proxy'])]
        buckets={k:[q for q in block if q['angle']==k]for k in modes}
        baseline=buckets['standard'];other=buckets['after_standard'];planned=buckets['first']
        def check(row):return row['stage'],row['uid'],row['trial']
        assert [check(a)for a in baseline]==[check(a)for a in other]==[check(a)for a in planned]
        pairs=[max([a,b],key=lambda v:(v['detectable'],v['strong'],v['exposed']))for a,b in zip(baseline,other,strict=True)]
        result={k:measured40(v)for k,v in buckets.items()}
        result.update(either=measured40(pairs),more=sum(not a['detectable']and b['detectable']for a,b in zip(baseline,other,strict=True)),
           lost=sum(a['detectable']and not b['detectable']for a,b in zip(baseline,planned,strict=True)))
        summaries[branch]=result
        print(branch,result,flush=True)
    frozen_file(GEOM40,dict(summary=summaries,basis=sha09(COMPLETE40),automatic=False,
        meaning='Opportunity for visual observation only. Either means at least one photograph contains sufficient pixels. No trained detector or automatic pass in this number.'))
def open40(key,answers=False):
    doc=read09(COMPLETE40);p=EVAL40/key
    assert sha09(p/'ready.json')==doc['stages'][key]
    h=read09(p/'ready.json')
    if h['images']is None:return None
    if not answers:return load30(p/'rgb.npz',h['images'])['pictures']
    assert PREDICTED40.is_file()and sha09(p/'withheld.json')==h['private']
    data=read09(p/'withheld.json')
    return data['targets'],np.argsort(data['permute']),np.unpackbits(load30(p/'regions.npz',data['mask'])['masks'],axis=2)>0
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='frames':prepare40()
        elif x=='check':geometry40()
        else:raise ValueError('unsupported command')
