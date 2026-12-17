"""Counterfactual clean references for training only. A second reference projected on an earlier photo is a group change."""
from cameras33 import *
from draw32 import targets32,raster32
from camera10 import accepted
from atlas24 import read24,full24,linked24,poses24,MAP24
from surface28 import edge28
from scipy.spatial import cKDTree
FIELD33=S33/'training'
RULEF33=FIELD33/'settings.json'
BASE33=192
PACK33=dict(side=BASE33,source_side=384,
    groups='For linked train or development scans A and A+B, project the target onto a frame of A with the measured training transform. Exposed extra group surfaces are proxy positives, with uncertain correspondence ignored. Whole groups are not true single-piece omissions.',
    generated='Training and development pairs only. Never open held-out labels or photos in this path. No real anomalous test frames are supplied. Bits 1 normal, 2 visible missing, 3 artificial occluder, 4 ignore.',
    surface='Reference contains uncorrected normal, depth, color and ownership only. Never copy the observed mask. Positions learned in the proposed camera space with stochastic geometric misregistration.')
def designmaps33():
    assert read09(BOOK32)==plan32()
    return dict(settings=PACK33,scene=sha09(BOOK32),mobile={k:sha09(MAP24/(k+'.json'))for k in ('train','dev')},
       code=codes24('maps33 cameras33 surface28 views24 atlas24 camera10 draw32 geometry29 ribbon30'))
def fields33(g,r,t,f,size=BASE33):
    q=NS(side=size,pp=np.float64([size*.5,size*.5]),fx=f*size*.5)
    draw=projection30(reference30(g),q,np.float64(r),np.float64(t))
    return signals33(g,draw,r,t)
def signals33(g,draw,r,t):
    hard=draw.mask
    ids=draw.ids
    assert ids.max()<=255
    edge=edge28(draw.norm,hard,ids)
    color=g.color[draw.face]if g.color is not None else np.zeros_like(draw.norm)
    d=128.+(draw.depth-t[2])*248.
    raw=np.concatenate([(draw.norm*126.5+127.5),color,d[:,:,None],edge[:,:,None],ids[:,:,None]],axis=2)
    raw[~hard]=0
    if not np.all(raw[hard,8]):raw[hard&(ids==0),8]=255
    return np.uint8(np.rint(raw.clip(0,255)))
def semantic33(a,b=None,c=None,unknown=None):
    # Labels follow the expected surface at the reference viewpoint. Ignore the invisible part of a removal.
    q=(a>0).astype('u1')
    if b is not None:q[b&(a>0)]=2
    if c is not None:q[c&(a>0)]=3
    if unknown is not None:q[unknown&(a>0)]=4
    return q
def projected33(z,i):
    assert z in ('train','dev')
    frames=public32(z,i)
    original=reserve25()[z][i]
    g=assembly32(original)
    d=targets32(z,i)
    pics=frames[np.argsort(d.order)]
    parts=[];tags=[];hints=[]
    for j,b in enumerate(d.rows):
        feature=fields33(g,np.float32(b['rotation']),np.float32(b['offset']),b['focal'])
        parts.append(feature)
        masks=cv2.resize(d.covers[j].astype('u1'),(BASE33,BASE33),interpolation=cv2.INTER_NEAREST_EXACT)>0
        intact=feature[:,:,8]
        diff=semantic33(intact,intact==b['number'],masks)
        if b['hidden']:diff[diff==2]=4
        if b['mode']=='occluded_control':
            assert np.array_equal(pics[2*j],pics[2*j+1])
            if (diff==4).any():diff[diff==4]=3
        tags.append(np.stack([semantic33(intact,None,masks),diff]))
        hints.append([b['number'],b['observable'],b['pixels'],b['printed']])
    fields=np.stack(parts)
    labels=np.concatenate(tags)
    return dict(frames=pics,fields=fields,labels=labels,indices=np.repeat(np.arange(len(parts)),2),
          meta=np.int32(hints),kinds=np.tile([0,1],len(parts)).astype('u1'))
def registered33(z,n):
    assert z in ('train','dev')and n in full24(z)
    a=linked24(n)
    g=normalized29(a.x,a.t,a.ids,np.minimum(255.,a.c[a.t].mean(1)*255.))
    return g,a
def photo_list33(z,n):
    assert z in ('train','dev')and n in full24(z)
    group=full24(z)[n]
    a=[]
    for q in group['views']:
        rgb=read24(z,n,q,'rgb')
        # read24 returns RGB arrays. Pad to the same 4:3 geometry as the full-frame prediction.
        assert rgb.shape==(576,768,3)
        a.append(canvas28(rgb)[0])
    return np.stack(a)
def align_train33(g,E,K,reg=None):
    e=E[:3,:3]
    c=E[:3,3]
    if reg is not None:
        u,v=np.asarray(reg['R']),np.asarray(reg['t'])
        r=u.T@e
        c=c@u+v
    else:r=e
    t=(g.origin-c)@r/g.diameter
    f=(K[0,0]+K[1,1])/1920.
    pp=(K[:2,2]/1920.+np.float64([0.,.125]))*BASE33
    camera=NS(side=BASE33,pp=pp,fx=f*BASE33*.5)
    assert np.isclose(np.linalg.det(r),1.,atol=.001)
    depth=(g.x@r+t)[:,2].min()
    if depth<.012:return None
    draw=projection30(reference30(g),camera,r,t)
    return NS(draw=draw,pack=signals33(g,draw,r,t),r=r,t=t,depth=(draw.depth-t[2])*g.diameter,c=c)
def adapt_train33(n,g,ref):
    goal=ref['goal']
    b,table=registered33(ref['role'],goal)
    u,v=np.asarray(ref['R']),np.asarray(ref['t'])
    q=(g.origin@u+v-b.origin)
    cloud=(g.x[g.t].mean(1)*g.diameter)@u+q
    target=b.x[b.t].mean(1)*b.diameter
    dist=cKDTree(cloud).query(target)[0]
    # Correspondences may be imprecise near contacts. Outer changes need positive depth support as well.
    return b,dist
def real_train33(z,n):
    g,parent=registered33(z,n);images=photo_list33(z,n)
    group=full24(z)[n]
    steps=[dict(v,role=z)for v in accepted(z)if v['start']==n and v['goal']in full24(z)]
    extras=[adapt_train33(n,g,s)for s in steps]
    frames=[];fields=[];cls=[];kind=[];stats=[]
    accepted_pairs=0
    for i,entry in enumerate(group['views']):
        E,K=poses24(n,entry['key'])
        curr=align_train33(g,E,K)
        if curr is None:continue
        mask=read24(z,n,entry,'fg')>0
        obs=np.zeros((BASE33,BASE33),bool)
        obs[24:168]=cv2.resize(mask.astype('f'),(192,144),interpolation=cv2.INTER_AREA)>.5
        true=curr.draw.mask;common=obs&true
        iou=common.sum()/max(1,(obs|true).sum())
        assert iou>.67,(z,n,i,float(iou))
        gold=semantic33(true,None,None,~obs)
        fields.append(curr.pack);frames.append(i);cls.append(gold);kind.append(2)
        stats.append([i,-1,int(common.sum()),int(true.sum())])
        if not steps:continue
        # Balanced, draw at most one registered counterfactual per photo. Different views cycle the eligible expansions.
        h=i%len(steps);q=steps[h];base,dist=extras[h]
        target=align_train33(base,E,K,q)
        if target is None:continue
        inside=target.draw.mask
        surface_dist=dist[target.draw.face]
        in_photo=np.zeros_like(inside)
        in_photo[24:168]=True
        center_rel=float((base.origin-(g.origin@np.asarray(q['R'])+np.asarray(q['t'])))@target.r[:,2])
        ahead=curr.depth-(target.depth+center_rel)
        positive=inside&in_photo&(surface_dist>=2.35)&((~obs&~true)|(common&(ahead>2.40)))
        same=common&inside&(surface_dist<1.45)&(np.abs(ahead)<1.80)
        if positive.sum()<35 or same.sum()<44:continue
        covered=inside&~(same|positive)
        labels=semantic33(inside,positive,None,covered)
        fields.append(target.pack);frames.append(i);cls.append(labels);kind.append(3)
        stats.append([i,h,int(positive.sum()),int(inside.sum())])
        accepted_pairs+=1
    assert len(frames)>0
    return dict(frames=images[np.int32(frames)],fields=np.stack(fields),labels=np.stack(cls),kinds=np.uint8(kind),
            indices=np.arange(len(fields)),meta=np.int32(stats))
def batchfile33(z,origin,name):
    assert z in ('train','dev')and origin in ('omr','scan')
    root=FIELD33/z/origin
    return root/((str(name) if origin=='scan'else'%03d'%int(name))+'.npz')
def write33(z,origin):
    frozen_file(RULEF33,designmaps33())
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    tic=perf_counter();files={}
    assert z in ('train','dev')and origin in ('scan','omr')
    group=list(full24(z))if origin=='scan'else list(range(len(reserve25()[z])))
    count=Counter()
    for i,name in enumerate(group):
        out=batchfile33(z,origin,name);meta=out.with_suffix('.json')
        if not meta.is_file():
            block=real_train33(z,name)if origin=='scan'else projected33(z,name)
            assert block['fields'].shape[1:]==(BASE33,BASE33,9)
            assert block['frames'].shape[1:]==(384,384,3)
            k=block['kinds'];truth=block['labels'];N=len(k)
            assert truth.shape==(N,BASE33,BASE33)
            v=truth==2
            signature=save30(out,block,S33)
            frozen_file(meta,dict(rule=sha09(RULEF33),hash=signature,kinds=np.bincount(k,minlength=4).tolist(),observations=N,positive=int(v.any((1,2)).sum()),
                area=int(v.sum()),unknown=int((truth==4).sum())))
        d=read09(meta)
        assert d['rule']==sha09(RULEF33)and d['hash']==sha09(out)
        count.update({k:d[k]for k in ('observations','positive','area','unknown')})
        files[str(name)]=sha09(meta)
        if i==0 or (i+1)%25==0:print(z,origin,i+1,len(group),count['observations'],'views',int(perf_counter()-tic),'s',flush=True)
    print(z,origin,count,flush=True)
    frozen_file(FIELD33/(z+'-'+origin+'.json'),dict(cases=dict(count),files=files,plan=sha09(RULEF33),
          annotations=sha09(MAP24/(z+'.json')if origin=='scan'else PAIRS32/(z+'.json'))))
def survey33(z,origin):
    root=read09(FIELD33/(z+'-'+origin+'.json'))
    assert root['plan']==sha09(RULEF33)
    for name,h in root['files'].items():
        p=batchfile33(z,origin,name)
        assert sha09(p.with_suffix('.json'))==h and sha09(p)==read09(p.with_suffix('.json'))['hash']
        yield name,p
if __name__=='__main__':
    for z in sys.argv[1:]:write33(*z.split(':'))
