"""Audit both instance maps against the rendering contract. Reassign unobservable
interventions to eligible models within the SAME partition using a fresh camera.
Predictions are never read here. Test labels are not exposed to model selection."""
from pairs82 import *
def index82(z):return WORLD/('index-'+z+'.json')
def path82(z,i):
    parent=home82(z,i)
    return parent/'extra'if (parent/'extra/sealed.json').is_file()else parent
def raw82(path):
    m=read09(path/'sealed.json');a=read09(path/'truth.json')
    assert sha09(path/'truth.json')==m['answers']
    v=load30(path/'truth.npz',a['maps'])
    return v,a['labels']
def fill82(z):
    before=read09(WORLD/('initial-'+z+'.json'))
    assert len(before['products'])==len(choices39()[z])
    missing=[]
    for i,stamp in before['products'].items():
        h=home82(z,int(i))
        assert sha09(h/'sealed.json')==stamp
        missing+=read09(h/'truth.json')['unfilled']
    print(z,'retry',len(missing),flush=True)
    if not missing:return
    added=defaultdict(list)
    rng=np.random.default_rng(165012+SPLITS.index(z))
    for k,seed in missing:
        for i in map(int,rng.permutation(len(before['products']))):
            actions=readmoves39(z,i)
            if k in actions and not actions[k]:continue
            row=choices39()[z][i];g=assembly32(row)
            item=pair82(g,row,[k,int(rng.integers(0,2**32-1))],actions,stable_parts82(row['part']))
            if item is not None:
                added[i].append(item);break
        else:raise ValueError('Cannot fill '+k)
    for i,new in added.items():
        h=home82(z,i);dest=h/'extra';v,l=raw82(h)
        a=read09(h/'sealed.json')
        photos=load30(h/'rgb.npz',a['photos'])['rgb'][np.argsort(v.pop('order'))]
        photos=np.concatenate([photos]+[item[0]['image']for item in new])
        v={k:np.concatenate([v[k],np.stack([q[0][k]for q in new])])for k in v}
        l.extend([q[1]for q in new])
        perm=rng.permutation(len(photos))
        frame=save82(dest/'rgb.npz',dict(rgb=photos[perm]))
        maps=save82(dest/'truth.npz',dict(order=perm,**v))
        frozen_file(dest/'truth.json',dict(labels=l,maps=maps,unfilled=[]))
        a.update(n=len(photos),photos=frame,answers=sha09(dest/'truth.json'))
        frozen_file(dest/'sealed.json',a)
def audit82(z):
    init82();fill82(z)
    design=recipe82()
    products=choices39()[z]
    seen=set();product=set();total=Counter();mix=Counter();meta={}
    past=set()
    for role in SPLITS[:SPLITS.index(z)]:
        past.update(read09(index82(role))['digests'])
    for i,row in enumerate(products):
        path=path82(z,i);m=read09(path/'sealed.json')
        assert row['geometry']==m['assembly']==design['roles'][z][i]and m['recipe']==sha09(RULE)
        assert product27(row)not in product;product.add(product27(row))
        v,labels=raw82(path);images=load30(path/'rgb.npz',m['photos'])['rgb']
        assert images.shape==(m['n'],384,384,3)and len(images)==2*len(labels)
        assert sorted(v['order'].tolist())==list(range(len(images)))
        for image in images:
            digest=digest82(image)
            assert digest not in past and digest not in seen
            seen.add(digest)
        restored=images[np.argsort(v['order'])]
        for j,label in enumerate(labels):
            a,b=restored[2*j:2*j+2];n=label['slot'];k=label['kind']
            nominal=v['truth'][j];oc=np.unpackbits(v['cover'][j],axis=1)>0
            obs1,obs2=v['observed'][j]
            assert label['design']==row['part'][n-1]['design']
            assert np.array_equal(obs1,nominal if k=='covered'else np.where(oc,0,nominal))
            assert obs2[oc].sum()==0
            assert int(obs2.max())<=len(row['part'])
            if k=='missing':assert not (obs2==n).any()
            if k=='covered':assert np.array_equal(obs2,np.where(oc,0,nominal))and (oc&(nominal==n)).any()
            good=(nominal==n)&~oc
            mask=np.unpackbits(v['delta'][j],axis=1)>0
            delta=np.abs(a.astype('i2')-b.astype('i2')).max(2)
            assert np.array_equal(mask,good&(delta>=8)&(k!='covered'))
            assert int(good.sum())==label['visible']and int(mask.sum())==label['signal']
            assert (k=='covered')==(not label['measurable'])
            assert k=='covered'or (int(mask.sum())>=10 and label['visible']>=24)
            if k in ('shift','rotate','replace'):assert label['after'] and label['after']!=row['part'][n-1]
            assert abs(float(np.linalg.det(v['camera'][j]))-1)<1e-4 and v['lens'][j]>0
            mix[k]+=1;total['instances']+=sum(len(np.unique(a[a!=0]))for a in [obs1,obs2])
            if k!='covered':
                for key in ['partial','small','similar','supported']:total[key]+=int(label[key])
            else:total['fully_hidden']+=int(label['visible']==0)
        meta[str(i)]=sha09(path/'sealed.json')
        if (i+1)%80==0:print(z,'audit',i+1,len(seen),flush=True)
    assert [mix[k]for k in KINDS]==LIMITS[z]
    stats=dict(photos=len(seen),products=len(product),pairs=dict(mix),**dict(total))
    frozen_file(index82(z),dict(recipe=sha09(RULE),audit=sha09(A/'audit82.py'),stats=stats,entries=meta,digests=sorted(seen)))
    print('audited',z,stats,flush=True)
@lru_cache(3)
def sealed82(z):
    r=read09(index82(z));assert r['recipe']==sha09(RULE) and r['audit']==sha09(A/'audit82.py')
    return r
def rgb82(z,i):
    path=path82(z,i)
    assert sha09(path/'sealed.json')==sealed82(z)['entries'][str(i)]
    return load30(path/'rgb.npz',read09(path/'sealed.json')['photos'])['rgb']
def answers82(z,i):
    assert z in ('train','dev')or (P/'v83/predicted.json').exists()
    path=path82(z,i)
    assert sha09(path/'sealed.json')==sealed82(z)['entries'][str(i)]
    data,truth=raw82(path)
    return NS(rows=[dict(x,equal=False)for x in truth],**data)
def targets82(z,i):
    q=answers82(z,i)
    return dict(n=len(q.rows),nominal=q.truth,covers=np.unpackbits(q.cover,axis=2)>0,delta=np.unpackbits(q.delta,axis=2)>0,order=q.order,cases=q.rows)
if __name__=='__main__':
    for z in sys.argv[1:]:audit82(z)
