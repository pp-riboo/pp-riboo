"""Aligned reference cameras for training and a component-disjoint geometric diagnostic.
The expected assembly has one immutable scan / palette / instance map for all of its photographs.
A real observed photo can be requested with or without an additional physical subassembly.
"""
from state44 import *
from atlas24 import linked24,read24
from geometry29 import normalized29
from peeling35 import layers35,sample35
from crops35 import field35,bilinear35,cropgrid35,region35,MIN35,PATCH35

CONFIG44=dict(unknown=255, minimum=MIN35, valid_pixels=12, fraction=.18, ahead_mm=2.4,
  assigned='Classifier is evaluated on every projected, manually checked geometry site with eight visible pixels. Non-annotated or uncertain parts remain in depth buffers for occlusion only. No test masks, presence decisions, scene name, reference indices, measured poses or labels in classifier features.',
  annotation='In front of measured surfaces by over 2.4 mm, or over confirmed background. Treat edges without depth or foreground agreement as unknown. Intersect the projected component with those changes. A positive event omits an entire component. Many of its bricks may be observed from the same frame.',
  perturb='Twice per frame with plane-camera calibration, once unchanged, once with the same seeded rotation, center and log-scale noise for all goals attached to one exposure. These cases are repeated measurements. Intrinsics use the released optical center in a 384-square letterbox.',
  color='One fixed scanner-derived median per labeled shape. Retain unknown mesh colors for context only. No colors sampled from the inspection image.')
IMAGE44=np.zeros((384,384),bool)
IMAGE44[48:336]=True
def as44(obj):
    assert len(obj.t)<750000 and len(obj.rows)<255
    expected=1+len(obj.rows)
    owners=obj.ids.astype('i').copy()
    assert 0<=owners.min()and owners.max()<expected
    owners[owners==0]=255
    rgb=np.float32(np.minimum(255.,obj.c[obj.t].mean(1)*255.))
    good=np.zeros(256,bool);parts=np.full(256,-1,'i')
    colors=np.zeros((256,3),'f')
    for i,q in enumerate(obj.rows,1):
        assert i==q['index']
        good[i]=q['usable']=='geometry' and q['confidence']=='geometry'
        parts[i]=int(q['origin'])
        colors[i]=q['rgb']
    rgb[owners!=255]=colors[owners[owners!=255]]
    g=normalized29(obj.x,obj.t,owners,rgb)
    g.sources=parts;g.valid=good;g.count=len(obj.rows);g.name=obj.n
    return g
@lru_cache(5)
def target44(split,n):
    assert n in dataset44(split)
    obj=linked24(n);entry=dataset44(split)[n]
    assert len(obj.rows)==len(entry['rows'])and obj.matched==entry['matched']
    for row,saved in zip(obj.rows,entry['rows'],strict=True):
        assert all(row[k]==saved[k]for k in ('index','origin','confidence','design','usable'))
    return as44(obj)
def seed44(n,frame):
    return int(hashlib.sha256(('ox44/'+n+'/'+frame).encode()).hexdigest()[:8],16)
def cam44(model,source,e,k,uid,link=None,jitter=False):
    if link is not None:
        assert source.name==link['start']and model.name==link['goal']
        v=np.float64(link['t']);a=np.float64(link['R'])
    else:
        assert model.name==source.name
        a=np.eye(3);v=np.zeros(3)
    M=e[:3,:3];c=e[:3,3]
    F=float((k[0,0]+k[1,1])/1920.)
    pp=(k[:2,2]/1920.+np.float64([0.,.125]))*384
    origin=(source.origin@a+v)
    R=a.T@M
    z=(source.origin-c)@M
    if jitter:
        rng=np.random.default_rng(seed44(source.name,uid))
        mag=rng.uniform(.55,1.35)
        R=R@cv2.Rodrigues(rng.standard_normal(3)*np.deg2rad(2.10)*mag)[0]
        z=z.copy()
        pp+=rng.standard_normal(2)*2.45*mag
        z[2]*=np.exp(rng.standard_normal()*.025*mag)
    offset=((model.origin-origin)@R+z)/model.diameter
    assert abs(np.linalg.det(R)-1.)<.001 and offset[2]+(model.x@R)[:,2].min()>.006
    return NS(rot=R,t=offset,f=F,pp=pp)
def layer44(ref,camera):
    return layers35(ref,camera.rot,camera.t,camera.f,384,camera.pp)
def depth44(g,c,m):
    # Recover metric camera Z at the rasterized triangle, not at its center.
    y,x=np.where(m.face[0]>=0)
    f=m.face[0,y,x]
    v=m.xyz[g.t[f,0]]
    n=g.norm[f]@np.float32(c.rot)
    uv=(np.column_stack([x,y])+.5-m.pp)/m.fx
    den=(n[:,:2]*uv).sum(1)+n[:,2]
    z=np.where(abs(den)>1.e-6,(v*n).sum(1)/np.where(abs(den)>1.e-6,den,1.),v[:,2])
    out=np.zeros((384,384),'f')
    out[y,x]=z*g.diameter
    return out
def reference44(model,source,e,k,frame,link,perturb):
    c=cam44(model,source,e,k,frame,link,perturb)
    return c,layer44(model,c)
def labels44(ref,observed,clean,camera,render,link,observed_mask):
    # Only called in the annotation path, never in the RGB-only score computation.
    ids=render.ids[0].copy()
    allowed=IMAGE44&ref.valid[ids]
    match=clean.ids[0]>0
    seen=match&observed_mask
    exposed=~match&~observed_mask
    absent=np.zeros_like(allowed)
    support=allowed&seen
    if link is not None:
        missing,=set(link['goal'].split('_'))-set(link['start'].split('_'))
        belongs=ref.sources[ids]==int(missing)
        gap=observed-depth44(ref,camera,render)
        # Exclude disocclusions from small registration errors and unreliable edge positions.
        absent=allowed&belongs&(exposed|(seen&(gap>CONFIG44['ahead_mm'])))
        support=allowed&~belongs&seen&(np.abs(gap)<1.9)
    labels=np.where(support,1,np.where(absent,2,0)).astype('u1')
    return ids,labels
def crop44(g,rgb,obs,c,m):
    # Same 28-channel encoding as crops35, with calibrated principal point and valid image bounds.
    owner=m.ids[0]
    mask=np.where(g.valid[owner]&IMAGE44,owner,0)
    ids,boxes,area=region35(mask)
    n=len(ids)
    if not n:
        return dict(pixels=np.zeros((0,48,48,28),'u1'),box=boxes,area=area,number=ids)
    points=cropgrid35(boxes)
    x,y=points.clip(0,383).astype('i').transpose(3,0,1,2)
    in_pic=(points>=0).all(-1)&(points<384).all(-1)&IMAGE44[y,x]
    focus=(owner[y,x]==ids[:,None,None])&in_pic
    behind=focus&(m.ids[1,y,x]>0)
    front=(owner[y,x]>0)&in_pic
    im=bilinear35(rgb,points)
    packed=field35(obs)
    fg=bilinear35(packed[:,:,:4],points*.5);rest=bilinear35(packed[:,:,4:],points*.5)
    current=sample35(g,m,c.rot,c.t,0,y,x)
    rear=sample35(g,m,c.rot,c.t,1,y,x)
    current[~front]=0;rear[~behind]=0
    data=np.concatenate([im,fg,rest,current,front[...,None]*np.uint8(255),rear,behind[...,None]*np.uint8(255),focus[...,None]*np.uint8(255)],axis=3)
    good=focus.any((1,2))
    assert data.shape==(n,PATCH35,PATCH35,28)and data.dtype==np.uint8
    return dict(pixels=data[good],box=boxes[good],area=area[good],number=ids[good])
def annotate44(region,owner,labels):
    pts=cropgrid35(region['box'])
    x,y=pts.clip(0,383).astype('i').transpose(3,0,1,2)
    expected=region['pixels'][...,27]>0
    hit=owner[y,x]==region['number'][:,None,None]
    good=np.where(expected,np.where(hit,labels[y,x],4),0).astype('u1')
    active=np.maximum(1,expected.sum((1,2)))
    changed=(good==2).sum((1,2));same=(good==1).sum((1,2))
    assert not ((changed>0)&(same>0)).any()
    counts=np.bincount(owner[labels==2],minlength=256)[region['number']]
    signal=(changed/active>=CONFIG44['fraction'])&(counts>=CONFIG44['valid_pixels'])
    valid=signal|(same/active>=.22)
    weights=np.where(valid,.6+.4*np.minimum(1.,(changed+same)/(.7*active)),0.).astype('f')
    return dict(gold=good,positive=signal.astype('u1'),weight=weights)
def frame44(split,source,index):
    n=source.name
    data=dataset44(split)[n]
    item=data['views'][index];key=item['key']
    e,k=poses24(n,key);obs=read44(split,n)
    mask=read24(split,n,item,'fg')
    fg=np.zeros((384,384),bool)
    fg[48:336]=cv2.resize(mask,(384,288),interpolation=cv2.INTER_AREA)>127
    c,m=reference44(source,source,e,k,key,None,False)
    obj=m.ids[0]!=0
    iou=float((fg&obj).sum()/max(1,(fg|obj).sum()))
    assert iou>.69,(n,index,iou)
    return NS(source=source,e=e,k=k,frame=key,rgb=obs['rgb'][index],raw=obs['estimate'][index],fg=fg,c=c,m=m,depth=depth44(source,c,m),iou=iou)
def observed44(frame,target,link=None,which=(False,True)):
    if link is not None:
        c,m=reference44(target,frame.source,frame.e,frame.k,frame.frame,link,False)
    else:c,m=frame.c,frame.m
    ids,labels=labels44(target,frame.depth,frame.m,c,m,link,frame.fg)
    rows=[]
    for noisy in which:
        if noisy:
            r,a=reference44(target,frame.source,frame.e,frame.k,frame.frame,link,True)
        else:r,a=c,m
        q=crop44(target,frame.rgb,frame.raw,r,a)
        q.update(annotate44(q,ids,labels))
        rows.append(q)
    return rows,np.where(labels==2,ids,0).astype('u1'),np.where(labels==1,ids,0).astype('u1')
if __name__=='__main__':
    cv2.setNumThreads(1)
    for s in ['dev']:
        spec=chains44(s)[0];src=target44(s,spec['start']);tgt=target44(s,spec['goal'])
        for i in [0,2,5]:
            sample=frame44(s,src,i)
            for goal,link in [(src,None),(tgt,spec)]:
                crops,missing,normal=observed44(sample,goal,link)
                print(src.name,goal.name,round(sample.iou,3),i,'missing pixels',int((missing>0).sum()),'labels',[(len(c['area']),int(c['positive'].sum()),int((c['weight']>0).sum()))for c in crops],flush=True)
