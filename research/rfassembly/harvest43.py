"""Additional instance supervision from 39 train only. Project the full isolated shape without using validation labels."""
from render39 import choices39,answers39,pictures39,FRAME39,assembly32,S39,save30,load30
from harvest26 import *
from collections import Counter
S43=P/'v43'
FEEDS43=S43/'teaching'
RULE43=FEEDS43/'plan.json'
FIN43=FEEDS43/'atlas.json'
SEED43=4306769
CONDITIONS43=dict(seed=SEED43,size=96,minimum=28,side=4,observable=[.10,1.35],fit=.8,
      tutorial='OOF-free paired views on all clean images in train only. Exact physical slot masks are computed before any image scoring. Screen and sensor occluders kept separate. One whole-shape render for each visible fragment. No product-specific fine-tuning.',
      teacher='Use reference identity for training. Prior 694-way codebook can be extended for study from visible training regions only. Reference sets stay unchanged at test time. Do not use edited test cases, held-out product RGB, manual user photographs or links to grade training.')
def rules43():
    return dict(parent=sha09(FRAME39/'train.json'),catalog=sha09(INDEX26),protocol=CONDITIONS43,
            source=codes24('harvest43 harvest26 paired26 catalog26 render39 reserve39 draw32 geometry29'))
def root43(i):return FEEDS43/('%04d'%i)
def pose43(g,ref,j):
    x=g.x@ref.camera[j]+ref.offset[j]
    assert (x[:,2]>.006).all()
    return 192.+x[:,:2]*(192.*ref.lens[j]/x[:,2:]),-x[:,2]
def triangles43(g):
    out={}
    for i in range(1,g.count+1):
        t=g.t[g.owner==i]
        used,remap=np.unique(t.ravel(),return_inverse=True)
        out[i]=used,remap.reshape(-1,3)
    return out
def entries43(i,scene):
    ref=answers39('train',i)
    rgb=pictures39('train',i)[np.argsort(ref.order)[::2]]
    m=ref.truth.copy()
    assert len(m)==len(rgb) and m.shape[1:]==(384,384)
    m[np.unpackbits(ref.cover,axis=2)>0]=0
    g=assembly32(scene)
    assert int(m.max())<=g.count
    parts=triangles43(g);items=[];data=[]
    rng=np.random.default_rng(SEED43+i*365)
    for j,im in enumerate(rgb):
        uv,z=pose43(g,ref,j)
        counts=np.bincount(m[j].ravel(),minlength=1+g.count)
        for n in np.flatnonzero(counts[1:]>=CONDITIONS43['minimum'])+1:
            slot=int(n);mask=m[j]==slot
            x,y,w,h=cv2.boundingRect(mask.astype('u1'))
            if min(w,h)<CONDITIONS43['side']:continue
            v,t=parts[slot]
            full=portrait26((uv[v],z[v],t),rng)
            ratio,fit,area=compare26(mask,full)
            stats=dict(photo=j,slot=slot,symbol=norm26(g.design[slot]),visible=int(counts[slot]),box=[x,y,x+w,y+h],
                       full=area,observed_fraction=ratio,proportional_fit=fit)
            if full is None or not admissible26(stats):continue
            photo=triplet26(NS(view=crop26(im,mask),reference=full.im))
            items.append(stats);data.append(photo)
    stack=np.stack(data)if data else np.empty((0,3,CUT26,CUT26),'u1')
    assert stack.shape==(len(items),3,CUT26,CUT26)
    return items,dict(triplets=stack,photos=rgb,instances=m.astype('u1'))
def saved43(i):
    d=root43(i)
    m=read09(d.with_suffix('.json'))
    assert m['rule']==sha09(RULE43)
    return m['labels'],load30(d.with_suffix('.npz'),m['payload'])
def build43():
    frozen_file(RULE43,rules43())
    groups=choices39()['train'];tic=perf_counter();meta={};size=Counter();seen=Counter()
    assert len(groups)==387
    old=set(list26('train'))
    cv2.setNumThreads(1)
    for i,scene in enumerate(groups):
        d=root43(i);p=d.with_suffix('.json')
        if not p.exists():
            labels,stream=entries43(i,scene)
            digest=save30(d.with_suffix('.npz'),stream,S43)
            frozen_file(p,dict(rule=sha09(RULE43),geometry=scene['geometry'],labels=labels,payload=digest,frames=len(stream['photos'])))
        card=read09(p)
        assert card['rule']==sha09(RULE43) and card['geometry']==scene['geometry']and card['payload']==sha09(d.with_suffix('.npz'))
        meta[str(i)]=sha09(p);size['images']+=card['frames']
        for t in card['labels']:
            size['instances']+=1;size['tiny']+=int(t['visible']<88);size['partial']+=int(t['observed_fraction']<.40)
            size['new']+=int(t['symbol']not in old)
            seen[t['symbol']]+=1
        if i==0 or (i+1)%25==0:print('39 to RF',i+1,'of',len(groups),dict(size),round(perf_counter()-tic,1),'s',flush=True)
    labels=sorted(seen.keys()-old)
    size['symbols']=len(seen);size['increment']=len(labels)
    result=dict(protocol=sha09(RULE43),registry=meta,counts=dict(size),extra=labels,frequency=dict(seen))
    frozen_file(FIN43,result)
    print('training harvest',dict(size),flush=True)
@lru_cache(1)
def atlas43():
    d=read09(FIN43);assert read09(RULE43)==rules43()and d['protocol']==sha09(RULE43)
    return d
def codes43():return list26('train')+atlas43()['extra']
if __name__=='__main__':build43()
