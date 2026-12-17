"""Per-instance evidence from RGB plus two geometry hypotheses at the predicted camera.
A part number, an image answer and a difference mask are never features. All projected instances are evaluated.
"""
from extra35 import *
from refocus35 import *
PATCH35=48
MIN35=8
REGION35=dict(resolution=PATCH35,minimum=MIN35,pad=1.52,least=26.,
     channels='RGB (3), estimated visible/full/cover/line/quality/world-normal (8), nominal normal/color/depth (7), surface flag (1), after removing this instance normal/color/depth (7), lower flag (1), subject (1).',
     spatial='Square around visible projection. UI positions are in the 384x384 original projection, pixel centers. Every reported site belongs to the rendered instance. Unseen surfaces are not candidates.',
     mask='Training only. 0 ignore, 1 observed intact, 2 observed change, 3 opaque occluder, 4 wrong projection. Color permutation, wrong pose and scale treatment never depend on evaluation labels.')
@lru_cache(4)
def plane35(n):
    v=(np.arange(n,dtype='f')+.5)/n-.5
    a,b=np.meshgrid(v,v)
    return np.dstack([a,b])
def cropgrid35(data,n=PATCH35):
    return data[:,None,None,:2]+plane35(n)[None]*data[:,None,None,2:3]
def region35(ids):
    assert ids.shape==(384,384)
    counts=np.bincount(ids.ravel(),minlength=2);counts[0]=0
    selected=np.flatnonzero(counts>=MIN35)
    if not len(selected):return selected,np.empty((0,3),'f'),counts[:0]
    y,x=np.where(ids>0);owner=ids[y,x]
    points=np.stack([x,y],axis=1)
    lo=np.full((len(counts),2),384,dtype='i');hi=np.zeros_like(lo)
    np.minimum.at(lo,owner,points);np.maximum.at(hi,owner,points+1)
    lo,hi=lo[selected],hi[selected]
    span=(hi-lo).max(1)*REGION35['pad']
    size=np.maximum(REGION35['least'],span)
    bounds=np.column_stack([.5*(lo+hi),size]).astype('f')
    return selected,bounds,counts[selected]
def bilinear35(x,uv):
    n,h,w,_=uv.shape
    assert n*h<32766
    ref=uv.reshape(n*h,w,2)
    val=cv2.remap(x,ref-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return val.reshape(n,h,w,-1)
def field35(obs):
    a=obs.astype('f').transpose(1,2,0)
    a[:,:,5:]=a[:,:,5:]*.5+.5
    return np.uint8(np.rint(np.clip(a,0.,1.)*255.))
def packcrop35(g,im,obs,r,t,f):
    # The net gets no index or part name. A projected patch is separate from its diagnostic trace.
    m=layers35(g,r,t,f)
    owner=m.ids[0]
    selected,bounds,counts=region35(owner)
    empty=np.empty((0,PATCH35,PATCH35,28),'u1')
    if not len(selected):return dict(pixels=empty,box=bounds,area=counts,number=selected)
    q=cropgrid35(bounds)
    x,y=q.clip(0,383).astype('i').transpose(3,0,1,2)
    ok=(q>=0).all(-1)&(q<384).all(-1)
    subject=(owner[y,x]==selected[:,None,None])&ok
    rear=subject&(m.ids[1,y,x]>0)
    front=(owner[y,x]>0)&ok
    pic=bilinear35(im,q)
    hints=field35(obs)
    one=bilinear35(hints[:,:,:4],q*.5)
    two=bilinear35(hints[:,:,4:],q*.5)
    present=sample35(g,m,r,t,0,y,x)
    nextpart=sample35(g,m,r,t,1,y,x)
    # Never use a background edge from an unrelated slot as the replacement for the target.
    present[~front]=0;nextpart[~rear]=0
    data=np.concatenate([pic,one,two,present,front[...,None]*np.uint8(255),nextpart,
                     rear[...,None]*np.uint8(255),subject[...,None]*np.uint8(255)],axis=3)
    valid=subject.any((1,2))
    assert data.shape[-1]==28 and data.dtype==np.uint8
    return dict(pixels=data[valid],box=bounds[valid],area=counts[valid],number=selected[valid])
def labelcrop35(record,truth,cover,gone,observable):
    # This routine is called only for training products, after rendering the input.
    num=record['number'][:,None,None]
    grid=cropgrid35(record['box'])
    x,y=grid.clip(0,383).astype('i').transpose(3,0,1,2)
    expected=record['pixels'][...,27]>0
    matching=(truth[y,x]==num)
    occluded=cover[y,x]
    gold=np.where(expected,np.where(occluded,3,np.where(matching,np.where(num==gone,2,1),4)),0).astype('u1')
    active=(num[:,0,0]==gone)
    lost=np.sum(gold==2,axis=(1,2));support=expected.sum((1,2))
    hits=active&(lost>0)&bool(observable)
    train=np.ones(len(gold),'f')
    train[active&~hits]=.0
    train[hits]=(.55+.45*np.minimum(1.0,lost[hits]/(.18*support[hits]+.1)))
    return dict(gold=gold,positive=hits.astype('u1'),weight=train)
def poolcrop35(rows):
    assert len(rows)>0
    n=np.int32([len(q['number'])for q in rows])
    out={k:np.concatenate([q[k]for q in rows])for k in rows[0]}
    out.update(lengths=n,index=np.repeat(np.arange(len(n),dtype='i'),n))
    assert np.all(np.isfinite(out['box']))and out['pixels'].shape[1:]==(PATCH35,PATCH35,28)
    assert np.all(out['area']>=MIN35)
    return out
def buildcrop35(z,i,model,style='color'):
    assert z in ('train','extra','dev','next','history','bird','unicorn')
    training=z in ('train','extra')
    if z in ('next','history'):assert(S35/'published.json').is_file()
    if z=='extra':
        g=assembly32(reserve25()['train'][i])
        source=entry35(i)
        photos=source['image'].reshape(-1,384,384,3)
        predicted=many28(model,photos)['combined']
    else:
        g,photos,old,obs=obtain35(model,z,i)
        predicted=obs['combined']
        camera=refocused35(z,i,style)
        if z=='train':expected=targets32('train',i)
    if style=='plain':g.color=None
    results=[]
    for j,im in enumerate(photos):
        if z=='extra':
            k=j//2
            g.palette=source['palette'][k];g.color=g.palette[g.owner]
            rot,t,f=[source[q][k]for q in ('rotation','offset','focal')]
        else:rot,t,f=[camera[q][j]for q in ('rot','t','focal')]
        item=packcrop35(g,im,predicted[j],rot,t,f)
        if training:
            if z=='extra':
                truth=source['truth'][k]
                cover=np.unpackbits(source['cover'][k],axis=1).astype(bool)
                loc,_,seen,_,_=source['v'][k]
                gone=int(loc if j%2 else 0)
            else:
                at=expected.order[j];k=at//2
                row=expected.rows[k];truth=expected.nominal[k]
                cover=expected.covers[k]
                gone=row['number']if at%2 else 0
                seen=row['observable']
            info=labelcrop35(item,truth,cover,gone,seen)
            item.update(info)
        results.append(item)
    return poolcrop35(results)
def verifycrop35():
    seed25(SEED29)
    m=latest28()
    for z,i in [('extra',1),('train',2),('dev',4)]:
        a=buildcrop35(z,i,m)
        assert np.all(np.sum(a['pixels'][...,27]>0,axis=(1,2))>0)
        assert a['lengths'].shape==(16,)
        if z=='dev':
            assert 'gold'not in a and 'weight'not in a
        else:
            assert np.all((a['gold']==2).any((1,2))|~a['positive'].astype(bool))
            assert np.all((a['pixels'][...,27]>0)==(a['gold']>0))
            assert np.sum(a['positive'])>=1
        print(z,'sites',len(a['number']),'usable',int(a.get('positive',np.array([])).sum()),int(a['pixels'].nbytes/1000000),'MB',flush=True)
if __name__=='__main__':verifycrop35()
