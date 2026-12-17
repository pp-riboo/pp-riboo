"""Counterfactual removal pairs in a right-handed pinhole camera.
The nominal reference remains immutable. Scanned/external products stay out of generated labels.
"""
from geometry29 import *
from render25 import palette25,material21,reserve25,EXTRA25,cook23
from cohort27 import group27 as history32,PROTO27,cohort27
from predict30 import save30,load30
S32=P/'v32'
BOOK32=S32/'pairs.json'
PAIRS32=S32/'generated'
SEED32=320587
COUNT32={'train':8,'dev':8,'next':12}
SIZE32=384
MODE32=['front','large','small','external_partial','angled','interior','clipped','occluded_control','back','distant','center_partial','thin']
def plan32():
    groups=reserve25()
    assert read09(PROTO27)==cohort27()
    assert len(groups['train'])==352 and len(groups['dev'])==40 and len(groups['next'])==56
    return dict(seed=SEED32,roles={k:[q['geometry'] for q in groups[k]]for k in COUNT32},images=COUNT32,modes=MODE32,
          script=codes24('draw32 geometry29 reserve25 cohort27 render25 look23 scatter21'),inputs=sha09(EXTRA25),research=sha09(PROTO27),
          rule='Synthetic clean and one removed. Same lens, illumination, background and hypothetical occluder per pair. No missing evidence when the slot cannot be seen. Only use rendered supervision from training OMR sets. Score 44 previously untested products separately from 12 older ones. No approval.',
          size=SIZE32,units='Right-handed, camera x right y down z forward, normalized square pinhole. No label overlays. Mask area measured at 384. Lighting approximate. Hidden control covers the changed region or removes a part already invisible. No physical stability guarantee for supported neighbours.')
def assembly32(row,changes=None):
    m=cook23(row['part'])
    assert m.owner.min()==1 and m.owner.max()==len(row['part'])<255
    if changes is not None:m.rgb=changes(m)
    g=from_cad29(m)
    g.palette=m.rgb.astype('f');g.count=len(m.rgb)-1
    g.design=[None]+[r['design']for r in row['part']]
    assert len(g.t)<500000
    return g
def camera32(g,rng,mode):
    # Sample orientations independently of answers. Include steep elevation, low angles, upside-down, arbitrary roll.
    if rng.random()<.32 or mode=='back':
        r=Rotation.random(random_state=rng).as_matrix()
    else:
        a=rng.uniform(-180,180);e=rng.uniform(8,65)
        roll=rng.uniform(-165,165)if mode=='angled'else rng.uniform(-23,23)
        r=basis23(a,-e,roll).T
    r=np.float32(r)
    f=float(np.exp(rng.uniform(np.log(1.22),np.log(6.9))))
    radius=rng.uniform(.36,.84)
    if mode in ('distant','thin'):radius=rng.uniform(.19,.46)
    if mode in ('large','clipped'):radius=rng.uniform(.64,.90)
    center=(rng.uniform(-1.,1.,2)*(.86*(1.-radius))).astype('f')
    if mode=='clipped':
        center[rng.integers(0,2)]=rng.choice([-1.,1.])*(1.-radius+rng.uniform(.035,.18))
    xyz=g.x@r
    z=float(np.max(np.ptp(xyz[:,:2],axis=0))*.5*f/radius)
    t=np.float32([0.,0.,max(z,.60)])
    for i in range(8):
        v=xyz+t
        uv=v[:,:2]*(f/v[:,2:].clip(.01))
        lo=uv.min(0);hi=uv.max(0)
        ctr=(lo+hi)*.5
        span=float((hi-lo).max()*.5)
        t[:2]+=(center-ctr)*(.87*t[2]/f)
        t[2]=np.clip(t[2]*(.28+.72*span/radius),.59,32.)
    assert (xyz[:,2]+t[2]).min()>.025
    return r,t,f
def raster32(g,rot,trans,focal,omit=(),size=SIZE32):
    ix=raster29(g,rot,trans,size,focal,omit)
    mask=ix>=0
    ids=np.where(mask,g.owner[ix],0).astype('u1')
    norm=g.norm@rot
    norm[norm[:,2]>0]*=-1.
    norm[:,2]*=-1.
    return NS(ids=ids,index=ix,fg=mask,norm=norm,face=ix)
def lamp32(n,rng):
    light=rng.uniform([-.88,-1.,.15],[.88,.45,1.1]);light/=np.linalg.norm(light)
    half=light+[0.,0.,1.];half/=np.linalg.norm(half)
    env=rng.uniform(.38,.72)+n[:,2]*rng.uniform(.05,.24)-n[:,1]*rng.uniform(.04,.26)
    amount=env+np.maximum(0,n@light)*rng.uniform(.29,.66)
    gloss=(n@half).clip(0.,1.)
    return light,np.float32(amount).clip(.22,1.23),np.float32(rng.uniform(8.,56.)*gloss**rng.uniform(14.,80.)+8.*gloss**6)
def optics32(g,q,seed):
    rng=np.random.default_rng(seed)
    s=SIZE32
    light,amt,gloss=lamp32(q.norm,rng)
    col=(g.color*amt[:,None]+gloss[:,None]+rng.uniform(-1.,9.)).clip(0.,250.)
    bg=material21(rng,s)
    ix=q.ids
    gap=(ix!=cv2.dilate(ix,None))|(ix!=cv2.erode(ix,None))
    edge=cv2.GaussianBlur(gap.astype('f'),(3,3),rng.uniform(.56,.91))
    normal=np.where(q.fg[:,:,None],q.norm[q.index],0.)
    ao=blurred32(np.maximum(0.,cv2.dilate(normal[:,:,2],np.ones((7,7),'u1'))-normal[:,:,2]),1.4)
    ink=col[q.index]*(1.-edge*rng.uniform(.06,.32)-ao*rng.uniform(.08,.25))[:,:,None]
    u,v=light[:2]*-rng.uniform(3,19)
    shadow=cv2.warpAffine(q.fg.astype('f'),np.float32([[1,0,u],[0,1,v]]),(s,s))
    shadow=blurred32(shadow,rng.uniform(2.,9.))
    result=bg*(1.-rng.uniform(.08,.44)*shadow[:,:,None])
    result[q.fg]=ink[q.fg]
    result*=rng.uniform(.87,1.14,(1,1,3))
    grain=rng.standard_normal(result.shape,dtype='f')*rng.uniform(0.,5.)
    return blurred32(result+grain,rng.uniform(.36,1.10)).clip(0.,255.).astype('u1')
def blurred32(q,sigma):return cv2.GaussianBlur(q,(0,0),sigma,borderType=cv2.BORDER_REPLICATE)
def pick32(q,mode,count,rng):
    hist=np.bincount(q.ids.ravel(),minlength=count+1);hist[0]=0
    visible=np.where(hist>=18)[0]
    if not len(visible):visible=np.array([int(hist.argmax())])
    assert hist.max()>0
    exterior=cv2.dilate((~q.fg).astype('u1'),None,iterations=2)>0
    rim=np.bincount(q.ids[exterior].ravel(),minlength=count+1)
    if mode=='occluded_control':
        hidden=np.where(hist[1:]==0)[0]+1
        if len(hidden):return int(rng.choice(hidden))
        return int(visible[np.argmin(hist[visible])])
    if mode in ('small','thin'):
        small=visible[hist[visible]<(225 if mode=='small'else 100)]
        if len(small):visible=small
        else:return int(visible[np.argmin(hist[visible])])
    elif mode=='interior':
        clean=visible[(rim[visible]==0)&(hist[visible]>50)]
        if len(clean):visible=clean
    elif mode in ('front','external_partial','center_partial','large'):
        viable=visible[hist[visible]>=250]
        if len(viable):visible=viable
    return int(rng.choice(visible))
def veil32(q,image,alternative,used,mode,rng):
    screen=np.zeros(q.fg.shape,'u1')
    y,x=np.where(used)
    if mode=='occluded_control'and not len(y):
        # Uniform background and sensor noise are identical and unaltered.
        return screen
    if mode in ('external_partial','center_partial','occluded_control'):
        if mode=='occluded_control':
            delta=np.any(image!=alternative,2)|used
            yy,xx=np.where(delta);p=int(rng.integers(2,9))
            a,b=xx.min()-p,yy.min()-p
            c,d=xx.max()+p,yy.max()+p
            cv2.rectangle(screen,(int(a),int(b)),(int(c),int(d)),1,-1)
        else:
            theta=rng.uniform(-np.pi,np.pi)
            normal=np.array([np.cos(theta),np.sin(theta)]);dx,dy=normal
            level=x*dx+y*dy
            boundary=np.quantile(level,rng.uniform(.53,.85))
            aim=np.float64([x.mean(),y.mean()]);p=aim+normal*(boundary-aim@normal)
            ortho=np.array([-dy,dx])
            h=max(22.,float(np.ptp(level))*.86)
            w=rng.uniform(.10,.43)*SIZE32
            poly=np.int32(np.rint([p-h*ortho,p+h*ortho,p+h*ortho-normal*w,p-h*ortho-normal*w]))
            cv2.fillConvexPoly(screen,poly,1)
    elif mode in ('angled','large')and rng.random()<.42:
        p=rng.integers(25,SIZE32-25,2);v=int(rng.integers(15,48))
        cv2.circle(screen,tuple(p),v,1,-1)
    if screen.any():
        a=screen>0
        medium=np.float32(rng.uniform([36,32,31],[223,207,235]))
        texture=(medium+rng.normal(0,3,(int(a.sum()),3))).clip(0,255).astype('u1')
        image[a]=texture;alternative[a]=texture
    return screen
def case32(g,phase,seed):
    mode=MODE32[phase];rng=np.random.default_rng(seed)
    r,t,f=camera32(g,rng,mode)
    full=raster32(g,r,t,f);number=pick32(full,mode,g.count,rng)
    alt=raster32(g,r,t,f,[number])
    true=full.ids==number
    assert not (alt.ids==number).any()
    assert not ((full.ids!=alt.ids)&~true).any()
    a=optics32(g,full,seed+3)
    b=optics32(g,alt,seed+3)
    cover=veil32(full,a,b,true,mode,rng)>0
    evidence=true&~cover
    delta=np.max(abs(a.astype('i2')-b.astype('i2')),2)
    hidden=not delta.any()
    if mode=='occluded_control':assert hidden and not evidence.any()
    count=int(evidence.sum())
    distinct=int((evidence&(delta>=8)).sum())
    # Newly revealed surfaces and shadow changes are allowed, not used as a label for a hidden slot.
    nominal=np.where(cover,0,full.ids)
    other=np.where(cover,0,alt.ids)
    record=dict(index=phase,mode=mode,number=int(number),label=g.design[number],rotation=r.tolist(),offset=t.tolist(),focal=f,
           before=int(true.sum()),pixels=count,printed=distinct,hidden=hidden,covered=int(cover.sum()),
           observable=bool(count>=24 and distinct>=10 and not hidden),small=count<256,
           partial=bool(true.sum()>0 and count<.55*true.sum()and count>0),same_pixels=int((delta==0).sum()),seed=seed)
    return NS(pair=np.stack([a,b]),reference=full.ids,visible=np.stack([nominal,other]),cover=cover,record=record,missing=evidence)
def capsule32(z,i):
    assert z in COUNT32 and i>=0
    return PAIRS32/z/('%03d'%i)
def make32(z,i):
    row=reserve25()[z][i]
    base=capsule32(z,i)
    meta=base/'ready.json';rgb=base/'observations.npz';maps=base/'labels.npz';card=base/'answer.json'
    if not meta.exists():
        root=SEED32+{'train':101,'dev':3000000,'next':8000000}[z]+i*2017
        rng=np.random.default_rng(root)
        q=assembly32(row)
        packets=[]
        for j in range(COUNT32[z]):
            color=rng.integers(0,8)
            temp=NS(**vars(q))
            if color<2:
                temp.palette=palette25(NS(rgb=q.palette),rng,1+int(color))
                temp.color=temp.palette[temp.owner]
            packets.append(case32(temp,j,root+35*j+29))
        order=rng.permutation(2*len(packets))
        digest=save30(rgb,dict(images=np.concatenate([p.pair for p in packets])[order]),S32)
        # Every annotation is kept in a distinct archive, to be opened only by training or the scorer.
        labels=save30(maps,dict(expected=np.stack([p.reference for p in packets]),
                 actual=np.concatenate([p.visible for p in packets]),covers=np.packbits(np.stack([p.cover for p in packets]),axis=2),
                 evidence=np.packbits(np.stack([p.missing for p in packets]),axis=2),order=order),S32)
        frozen_file(card,dict(hashes=labels,info=[q.record for q in packets]))
        frozen_file(meta,dict(weights=sha09(BOOK32),reference=row['geometry'],size=len(packets),frames=digest,answers=sha09(card)))
    h=read09(meta)
    assert h['weights']==sha09(BOOK32)and h['frames']==sha09(rgb)and h['answers']==sha09(card)
    assert h['reference']==row['geometry']and read09(card)['hashes']==sha09(maps)
    return sha09(meta)
def paired32(z):
    if z=='next':
        assert (S32/'allow-held-out.json').is_file()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(BOOK32,plan32())
    records={};start=perf_counter()
    for i in range(len(reserve25()[z])):
        records[str(i)]=make32(z,i)
        if i==0 or (i+1)%25==0:print(z,i+1,'products',len(records)*COUNT32[z],'camera pairs',int(perf_counter()-start),'s',flush=True)
    frozen_file(PAIRS32/(z+'.json'),dict(split=z,design=sha09(BOOK32),products=records))
def public32(z,i):
    base=capsule32(z,i)
    rec=read09(PAIRS32/(z+'.json'))
    assert rec['design']==sha09(BOOK32)and rec['products'][str(i)]==sha09(base/'ready.json')
    return load30(base/'observations.npz',read09(base/'ready.json')['frames'])['images']
def targets32(z,i):
    if z=='next':assert (S32/'held-out-predictions.json').is_file()
    base=capsule32(z,i)
    assert read09(base/'ready.json')['answers']==sha09(base/'answer.json')
    record=read09(base/'answer.json')
    values=load30(base/'labels.npz',record['hashes'])
    covers=np.unpackbits(values['covers'],axis=2).astype(bool)
    masks=np.unpackbits(values['evidence'],axis=2).astype(bool)
    assert (np.sort(values['order'])==np.arange(2*len(covers))).all()
    return NS(rows=record['info'],nominal=values['expected'],labels=values['actual'],order=values['order'],covers=covers,missing=masks)
def check32():
    r=reserve25()['dev']
    catalog=[]
    for i in (0,12,26):
        g=assembly32(r[i])
        for j in range(len(MODE32)):
            p=case32(g,j,SEED32+721*i+37*j)
            catalog.append(p.record['observable'])
            assert p.pair.shape==(2,SIZE32,SIZE32,3)and p.pair.dtype==np.uint8
            assert (p.missing==((p.reference==p.record['number'])&~p.cover)).all()
    print('render unit tests',len(catalog),sum(catalog),'visible')
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='unit':check32()
        else:paired32(x)
