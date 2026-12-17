"""New training exposures for thin, same-color, inside, and partially visible sites.
The model never sees the masks used in generation. All 3D products belong to the original training bank.
"""
from peeling35 import *
from draw32 import raster32,veil32,optics32,palette25
EXTRA35=S35/'additional'
DETAIL35=EXTRA35/'design.json'
MODES35=['small','same','edge','partial','behind','partial_small','indoor','distant']
SEED35=35918331
def extra_rule35():
    return dict(source=sha09(BOOK32),software=codes24('extra35 draw32 geometry29 render25 scatter21 atlas24'),
      conditions=MODES35,seed=SEED35,scope='Training products only. Newly generated intact/one-removed pairs. Mild calibration drift or rigid noise for the common intact reference, independent of which slot is removed. No test exposures. Public MobileBrick training surface-free background patches mixed into some generated views. No other images.')
@lru_cache(1)
def tables35():
    # Training background variation. Avoid transferring any actual annotated assembly.
    rng=np.random.default_rng(SEED35+8888)
    bank=[]
    for n,group in full24('train').items():
        for q in group['views'][::10]:
            image=read24('train',n,q,'rgb')
            fg=read24('train',n,q,'fg')>0
            foreground=cv2.dilate(fg.astype('u1'),None,iterations=16)
            for j in range(14):
                s=int(rng.integers(110,251))
                y=int(rng.integers(0,576-s));x=int(rng.integers(0,768-s))
                if np.any(foreground[y:y+s,x:x+s]):continue
                bank.append(image[y:y+s,x:x+s].copy())
                break
    assert len(bank)>20
    return bank
def choose35(g,fr,mode,rng):
    area=np.bincount(fr.ids.ravel(),minlength=g.count+1)[1:]
    touch=(cv2.dilate((~fr.fg).astype('u1'),None,iterations=2)>0)
    border=np.bincount(fr.ids[touch],minlength=g.count+1)[1:]
    threshold=27 if mode in ('small','distant')else 84 if mode=='partial_small'else 165
    ok=area>=threshold
    if not ok.any():ok=area==area.max()
    assert area[ok].min()>0
    score=np.zeros_like(area,dtype='d')
    if mode in ('small','distant','partial_small'):
        goal=rng.uniform(42.,213.)if mode!='partial_small'else rng.uniform(160.,515.)
        score-=np.abs(np.log((area+1.)/goal))
    elif mode=='edge':score+=1.3*(border>0)
    elif mode in ('behind','indoor'):score+=1.8*(border==0)
    elif mode=='same':
        equal=np.linalg.norm(g.palette[1:,None]-g.palette[None,1:],axis=-1)<32.
        score+=np.log((equal&(area>12)[None,:]).sum(1)+.25)
    a=np.flatnonzero(ok)
    return int(a[np.argmax(score[a]+rng.uniform(-.64,.64,size=len(a)))]+1)
def surroundings35(a,b,front,alternate,rng):
    if rng.random()>.56:return
    bank=tables35()
    bg=cv2.resize(bank[rng.integers(len(bank))],(384,384),interpolation=cv2.INTER_LINEAR)
    bg=np.rot90(bg,rng.integers(4))
    k=float(rng.uniform(.4,.88))
    for frame,v in ((a,front),(b,alternate)):
        m=(~v.fg).astype('f')
        # Colors near object contours still include optical bleed from the original rendering.
        w=(k*cv2.GaussianBlur(cv2.erode(m,None),(5,5),.9))[:,:,None]
        frame[:]=np.uint8(np.rint(frame*(1.-w)+bg*w))
def drift35(r,t,f,rng):
    sigma=float(rng.choice([.22,.46,.64,1.04,1.82,3.8]))
    r1=r@Rotation.from_rotvec(rng.normal(0,.0071*sigma,3)).as_matrix()
    crop=t[:2]*f/t[2]
    c=crop+rng.normal(0,sigma/212.,2)
    ratio=math.exp(rng.normal(0,.042*sigma))
    f1=float(np.clip(f*ratio,1.,9.5))
    z1=np.clip(t[2]*f1/f*math.exp(rng.normal(0.,.0041*sigma)),.59,34.)
    t1=np.r_[c*z1/f1,z1]
    return r1,t1,f1
def example35(orig,index,i):
    mode=MODES35[index]
    rng=np.random.default_rng(SEED35+i*4201+index*47)
    core=NS(**vars(orig))
    if mode=='same' or rng.random()<.23:
        core.palette=palette25(NS(rgb=orig.palette),rng,2 if mode=='same'else 1)
        core.color=core.palette[core.owner]
    proj={'edge':'clipped','behind':'large','partial':'angled','distant':'distant','small':'front','partial_small':'back','same':'interior','indoor':'large'}[mode]
    r,t,f=camera32(core,rng,proj)
    pose=drift35(r,t,f,rng)
    q=raster32(core,r,t,f)
    num=choose35(core,q,mode,rng)
    alt=raster32(core,r,t,f,[num])
    used=q.ids==num
    assert used.any()and not (alt.ids==num).any()and not ((alt.ids!=q.ids)&~used).any()
    illum=int(rng.integers(1,2**31-1))
    a=optics32(core,q,illum);b=optics32(core,alt,illum)
    surroundings35(a,b,q,alt,rng)
    cover=veil32(q,a,b,used,'center_partial' if mode.startswith('partial')else rng.choice(['angled','front','large']),rng)>0
    if rng.random()<.42:
        quality=int(rng.integers(49,91))
        for rgb in (a,b):
            ok,stream=cv2.imencode('.jpg',rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,quality])
            assert ok
            rgb[:]=cv2.imdecode(stream,cv2.IMREAD_COLOR)[:,:,::-1]
    evidence=used&~cover
    diff=np.abs(a.astype('i2')-b.astype('i2')).max(2)>=8
    area=int(evidence.sum())
    measurable=area>=24 and (diff&evidence).sum()>=10
    return dict(image=np.stack([a,b]),truth=q.ids,cover=np.packbits(cover,axis=1),v=np.int32([num,area,int(measurable),int(used.sum()),int(((alt.ids>0)&evidence).sum())]),rotation=pose[0],offset=pose[1],focal=pose[2],palette=core.palette)
def asset35(i):
    assert 0<=i<len(reserve25()['train'])
    return EXTRA35/('%03d.npz'%i)
def entry35(i):
    p=asset35(i);a=read09(p.with_suffix('.json'))
    assert a['design']==sha09(DETAIL35) and a['target']==reserve25()['train'][i]['geometry']
    return load30(p,a['digest'])
def render35():
    seed25(SEED29);torch.set_num_threads(2);cv2.setNumThreads(1)
    frozen_file(DETAIL35,extra_rule35())
    started=perf_counter();log={};totals=Counter()
    for i,row in enumerate(reserve25()['train']):
        p=asset35(i);card=p.with_suffix('.json')
        if not card.exists():
            g=assembly32(row)
            samples=[example35(g,k,i)for k in range(len(MODES35))]
            record={k:np.stack([d[k]for d in samples])for k in samples[0]}
            v=record['v']
            counts=dict(total=len(v),observable=int(v[:,2].sum()),small=int(((v[:,1]<256)&(v[:,2]>0)).sum()),
             partial=int(((v[:,1]<v[:,3]*.55)&(v[:,2]>0)).sum()),covered_back=int(((v[:,4]>.7*v[:,1])&(v[:,2]>0)).sum()))
            state=save30(p,record,S35)
            frozen_file(card,dict(digest=state,counts=counts,target=row['geometry'],design=sha09(DETAIL35)))
        info=read09(card)
        assert info['digest']==sha09(p)and info['target']==row['geometry']and info['design']==sha09(DETAIL35)
        totals.update(info['counts']);log[str(i)]=sha09(card)
        if not i or(i+1)%24==0:print(i+1,'train products',dict(totals),int(perf_counter()-started),'s',flush=True)
    frozen_file(EXTRA35/'train.json',dict(products=log,counts=dict(totals),design=sha09(DETAIL35)))
    print('extra pairs',totals,flush=True)
if __name__=='__main__':render35()
