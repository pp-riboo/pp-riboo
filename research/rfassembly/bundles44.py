"""Keep physical state, observed pixels, candidate projections and local supervision separate."""
from observed44 import *
from crops35 import poolcrop35
from collections import defaultdict

BANK44=ROOT44/'sites'
SCHEME44=BANK44/'procedure.json'
def scheme44():
    assert read09(POLICY44)==plan44()
    manifests={}
    for z in ('train','dev'):
        f=FEATURES44/(z+'.json')
        assert read09(f)['plan']==sha09(POLICY44)
        manifests[z]=sha09(f)
    return dict(study=sha09(POLICY44),spec=CONFIG44,features=manifests,program=codes24('observed44 bundles44 peeling35 crops35 geometry29'))
def units44(z):
    targets={n:{n:None}for n in dataset44(z)}
    for link in chains44(z):targets[link['start']][link['goal']]=link
    return targets
def chunk44(z,n,target):
    assert z in ('train','dev') and n in dataset44(z) and target in dataset44(z)
    return BANK44/z/(n+'-'+target)
def files44(stem):
    return {k:stem.with_suffix('.'+k+'.npz')for k in ('features','targets')}
def save_blocks44(path,values):
    assert path.resolve()==path and path.is_relative_to(ROOT44)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('xb')as f:np.savez_compressed(f,**values)
    with np.load(path,allow_pickle=False)as old:
        assert set(values)==set(old.files)
        for k,d in values.items():assert np.isfinite(d).all()and np.array_equal(d,old[k])
    return sha09(path)
def report44(bank,truth):
    counts=Counter()
    frames=len(truth['add'])
    assert len(bank['lengths'])==2*frames
    areas=bank['area']
    prime=truth['positive']>0
    ids=bank['number']
    assert len(areas)==len(prime)==len(ids) and prime.sum()<=len(areas)
    assert (ids>=1).all()and(ids<255).all()
    eligible=np.bincount(bank['index'],weights=prime,minlength=2*frames)
    active=(truth['weight']>0.)
    observed=truth['add'].reshape(frames,-1)
    number=np.stack([np.bincount(q,minlength=256)for q in observed])
    number[:,0]=0
    hits=number>=CONFIG44['valid_pixels']
    counts.update(frames=frames,visible=int(hits.any(1).sum()),small_only=int(((number.max(1)<96)&hits.any(1)).sum()),
        sites=len(ids),training=int(active.sum()),positive=int(prime.sum()),others=int((~prime&active).sum()),
        cropped=int((eligible.reshape(-1,2)[:,1]>0).sum()),small_positive=int((prime&(areas<90)).sum()),
        calibrated=int((eligible.reshape(-1,2)[:,0]>0).sum()),empty=int((bank['lengths']==0).sum()))
    return dict(counts)
def produce44(z,n,goal,link):
    stem=chunk44(z,n,goal);meta=stem.with_suffix('.json')
    files=files44(stem)
    if not meta.is_file():
        src=target44(z,n);model=target44(z,goal)
        frames=dataset44(z)[n]['views']
        rows=[];changes=[];iou=[]
        for i in range(len(frames)):
            p=frame44(z,src,i)
            regions,added,stable=observed44(p,model,link)
            assert not ((added>0)&(stable>0)).any()
            if n==goal:assert not added.any()
            rows+=regions;changes.append(added);iou.append(p.iou)
        features=poolcrop35(rows)
        targets={k:features.pop(k)for k in ['gold','positive','weight']}
        targets['add']=np.stack(changes)
        hashes={k:save_blocks44(files[k],v)for k,v in [('features',features),('targets',targets)]}
        stats=report44(features,targets)
        frozen_file(meta,dict(procedure=sha09(SCHEME44),reference=goal,source=n,photos=read09(framefile44(z,n).with_suffix('.json'))['pixels'],
                       stats=stats,checksums=hashes,alignment=np.round(np.quantile(iou,[0,.5,1]),5).tolist()))
    info=read09(meta)
    assert info['procedure']==sha09(SCHEME44)and n==info['source']and info['reference']==goal
    for k,p in files.items():assert sha09(p)==info['checksums'][k]
    return info,sha09(meta)
def gather44(z):
    cv2.setNumThreads(1)
    frozen_file(SCHEME44,scheme44())
    start=perf_counter();items={};i=0;checks=defaultdict(set)
    totals={'normal':Counter(),'pending':Counter()}
    batch=units44(z)
    pairs=sum(map(len,batch.values()))
    for n,goals in batch.items():
        for q,h in goals.items():
            v,sha=produce44(z,n,q,h)
            checks[n].add(v['photos'])
            role='normal'if n==q else'pending'
            totals[role].update(v['stats'])
            items[n+'-'+q]=dict(sha=sha,source=n,reference=q,role=role)
            i+=1
            if i==1 or i%4==0 or i==pairs:print('aligned real',z,i,'/',pairs,totals['pending']['positive'],'supervised observations',round(perf_counter()-start,1),'s',flush=True)
    assert all(len(x)==1 for x in checks.values()) and len(checks)==len(batch)
    assert totals['normal']['frames']==read09(POLICY44)['summary'][z]['images']
    assert totals['normal']['positive']==0 and totals['pending']['positive']>0
    frozen_file(BANK44/(z+'.json'),dict(source=sha09(SCHEME44),parts=items,totals=totals))
    print(z,{k:dict(v)for k,v in totals.items()},flush=True)
@lru_cache(3)
def open_index44(z):
    assert z in ('train','dev')
    info=read09(BANK44/(z+'.json'))
    assert info['source']==sha09(SCHEME44)
    return info['parts']
def region44(z,key,need_label=False):
    row=open_index44(z)[key];stem=chunk44(z,row['source'],row['reference'])
    meta=stem.with_suffix('.json')
    assert sha09(meta)==row['sha']
    paths=files44(stem);checks=read09(meta)['checksums']
    d=load30(paths['features'],checks['features'])
    assert not any(k in d for k in ('gold','positive','weight','add'))
    if need_label:
        truth=load30(paths['targets'],checks['targets'])
        for k in ('gold','positive','weight'):d[k]=truth[k]
    return d
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='smoke':
            h=chains44('dev')[0]
            print('verified input',scheme44()['features'].keys(),h['start'],h['goal'])
        elif arg in ('dev','train'):gather44(arg)
        else:raise ValueError('unknown split')
