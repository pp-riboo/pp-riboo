"""Training pairs and independent development cohorts. No user media and no held-out labels."""
from paired26 import *
INFO26=PAIRS26/'settings.json'
def terms26():
    return dict(book=sha09(INDEX26),source=codes24('paired26 harvest26 atlas24 render25'),resolution=CUT26,
       seed=SEED26,roles={z:dict(scans=sha09(MAP24/(z+'.json')),cad=sha09(CAD25/(z+'.json')))for z in ('train','dev')},
       valid='Training only. Stable visible fragment with projected area at least 10%, at most 135% of ideal, and >=80% pixel containment in isolated shape. All development observations counted whatever the ratio. Alias handling frozen. Never provide upright pose or true shape to the photo-only predictor.')
def chunks26(split,source):
    root=PAIRS26/split/source
    if source=='mobile':
        for n,case in full24(split).items():
            def pieces(n=n,size=len(case['views'])):
                for j in range(size):yield from component26(split,n,j)
            yield root/n,pieces
    elif source=='context':
        out=defaultdict(list)
        for parts,meta,i,j in cad25(split):out[i].append((parts,meta,i,j))
        for i,b in out.items():
            def pieces(b=b):
                m=cook23(b[0][0]['part'])
                for spec in b:yield from dense26(split,*spec,m)
            yield root/f'{i:04}',pieces
    else:raise ValueError('unknown data type')
def triplet26(unit):
    ref=unit.reference
    if ref is None:small=np.full((CUT26,CUT26),127,'u1')
    else:small=cv2.resize(ref,(CUT26,CUT26),interpolation=cv2.INTER_AREA)
    return np.concatenate((unit.view,small[None]))
def admissible26(row):
    return row['proportional_fit']>=.80 and .1<=row['observed_fraction']<=1.35
def build_pairs26(split,source):
    assert split in ('train','dev')
    frozen_file(INFO26,terms26())
    blocks={}
    stats=Counter();training=Counter();num=0;certified=0
    stamp=perf_counter()
    for pos,(key,fab)in enumerate(chunks26(split,source),1):
        meta=key.with_suffix('.json');file=key.with_suffix('.npy')
        assert key.resolve()==key and key.is_relative_to(PAIRS26)
        if not meta.exists():
            q=list(fab())
            assert q
            records=[b.stats for b in q]
            images=np.stack([triplet26(b)for b in q])
            file.parent.mkdir(exist_ok=True,parents=True)
            if not file.exists():
                with file.open('xb')as out:np.save(out,images,allow_pickle=False)
            else:
                assert np.array_equal(images,np.load(file,allow_pickle=False))
            frozen_file(meta,dict(plan=sha09(INFO26),labels=records,digest=sha09(file)))
        stored=read09(meta)
        assert stored['plan']==sha09(INFO26)and stored['digest']==sha09(file)
        blocks[key.name]=sha09(meta)
        for q in stored['labels']:
            assert q['symbol']in list26('development')
            num+=1
            stats['all']+=1;vis=q['observed_fraction']
            stats['under_10'if vis<.1 else 'under_40'if vis<.4 else'under_70'if vis<.70 else 'open']+=1
            if split=='train':
                assert q['symbol']in list26('train')
                if admissible26(q):training[q['symbol']]+=1
            certified+=int(admissible26(q))
        if pos%48==0 or(source=='mobile'and pos%10==0):
            print(split,source,pos,num,certified,'s',int(perf_counter()-stamp),flush=True)
    report=dict(plan=sha09(INFO26),groups=blocks,total=num,passes=certified,used=certified if split=='train'else num,
         classes=dict(training),visibility=dict(stats))
    if source=='mobile':assert num==read09(MAP24/(split+'.json'))['shape_count']
    print(split,source,len(blocks),num,certified,len(training),stats,round(perf_counter()-stamp,1),flush=True)
    frozen_file(PAIRS26/split/(source+'.json'),report)
def loaded_pairs26(split,source,limit=True):
    assert split in ['train','dev']
    prefix=PAIRS26/split
    data=read09(prefix/(source+'.json'))
    assert data['plan']==sha09(INFO26)and terms26()==read09(INFO26)
    records=[];stacks=[]
    for key,digest in data['groups'].items():
        path=prefix/source/(key+'.json');assert sha09(path)==digest
        meta=read09(path)
        file=path.with_suffix('.npy');assert meta['digest']==sha09(file)
        labels=[dict(a,scene=key,source=source)for a in meta['labels']]
        images=np.load(file,allow_pickle=False)
        assert images.dtype==np.uint8 and images.shape==(len(labels),3,CUT26,CUT26)
        if split=='train' and limit:
            chosen=np.array([admissible26(x)for x in labels])
            labels=[r for r,flag in zip(labels,chosen)if flag]
            images=images[chosen]
        records.extend(labels);stacks.append(images)
    assert len(records)==data['used'if limit else 'total']
    return np.concatenate(stacks),records
def preview26():
    items=list(component26('train','0013',5))+list(component26('train','1336',5))[:5]
    if not (PAIRS26/'pair-examples.png').exists():
        out=showpair26(items)
        with (PAIRS26/'pair-examples.png').open('xb')as f:f.write(cv2.imencode('.png',out)[1].tobytes())
if __name__=='__main__':
    cv2.setNumThreads(1)
    for z in sys.argv[1:]:
        for source in ('mobile','context'):build_pairs26(z,source)
    preview26()
