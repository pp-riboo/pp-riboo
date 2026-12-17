"""Known occlusion is different from absence. Record visible and unobstructed masks of the same actually rendered shape."""
from materials16 import *
D16=S16/'paired'
def choices16():
    return dict(source=sha09(A/'scenes16.py'),pool=sha09(BANK16/'setup.json'),
        memory=sha09(PICK16),cameras=sha09(DATA16/'learn.json'),
        rules='One clean and two occluded versions of each RGB. The two labels concern only the shape actually in the photograph, never filling an absent brick from the nominal guide. Twin requests share all pixels. No test material.')
def random_piece16(rng,items):
    return items[int(rng.integers(len(items)))]
def material16(rng,piece):
    if rng.random()>.46:return piece
    rgb=piece.copy()
    value=piece[:,:,:3].astype('f')
    tint=np.array([rng.uniform(.05,1.)for _ in range(3)])
    rgb[:,:,:3]=np.uint8(np.clip(tint*(np.max(value,2,keepdims=True)*.58+97*(piece[:,:,3:]>127)),0,255))
    return rgb
def tone16(rng,bg):
    shade=rng.uniform(.88,1.09,3)
    if rng.random()<.12:bg=bg*.35+bg.mean(2,keepdims=True)*.65
    res=bg*(shade*rng.uniform(.77,1.19)).reshape(1,1,3)+rng.uniform(-12,17)
    res+=rng.standard_normal((*bg.shape[:2],1),dtype='f')*rng.uniform(1.,6.)
    if rng.random()<.6:res=cv2.GaussianBlur(res,(5,5),rng.uniform(.3,1.35))
    return np.uint8(res.clip(0,255))
def wrap16(rng,image,mask,form,loose):
    # The placement of an occluder is conditioned on a TRAIN/DEV mask in synthesis only.
    h,w=mask.shape
    x,y,dx,dy=cv2.boundingRect(mask.astype('u1'))
    area=mask.sum();cx=x+.5*dx;cy=y+.5*dy
    z0=mask.astype('u1')
    best=None;fee=1.
    goal=float(rng.uniform(.13,.60))
    for attempt in range(5):
        theta=rng.uniform(-np.pi,np.pi)if rng.random()<.68 else rng.integers(4)*np.pi*.5+rng.normal(0,.08)
        v=np.float32([np.cos(theta),np.sin(theta)]);u=np.array([-v[1],v[0]])
        size=abs(dx*v[0])+abs(dy*v[1])
        center=np.array([cx,cy])+rng.uniform(-.23,.23)*size*v
        out=image.astype('f').copy()
        if form=='blocks':
            layer=np.zeros_like(z0,dtype=bool)
            for _ in range(int(rng.integers(1,5))):
                loc=center+rng.uniform(-.32,.32,2)*max(dx,dy)
                layer|=draw15(out,material16(rng,random_piece16(rng,loose)),loc,rng.uniform(.28,.95)*max(dx,dy),rng.uniform(-180,180))
        else:
            layer=np.zeros_like(z0)
            k=int(rng.integers(1,5))if form=='rods'else 1
            rad=rng.uniform(.64,1.15)*.5*size*goal/k
            if form=='lobes':
                for _ in range(int(rng.integers(1,5))):
                    pos=center+rng.uniform(-.2,.2)*size*u
                    cv2.ellipse(layer,tuple(np.int32(pos)),(max(5,int(rad)),max(14,int(rng.uniform(.21,.73)*size))),
                                float(np.rad2deg(theta)),0,360,1,-1)
            else:
                gap=rng.uniform(.31,.66)*size/max(k-1,1)
                for j in range(k):
                    r=rad*rng.uniform(.68,1.45)
                    px=center+gap*(j-.5*(k-1))*v
                    height=rng.uniform(.38,1.7)*max(dx,dy)
                    a,b=u*height,v*r
                    cv2.fillConvexPoly(layer,np.int32([px-a+b,px+a+b,px+a-b,px-a-b]),1)
            layer=layer>0
        frac=(layer&mask).sum()/max(1,area)
        cost=abs(goal-frac)
        if cost<fee:
            fee=cost;best=out,layer
        if fee<.11:break
    out,layer=best
    if form!='blocks':
        fg=layer.astype('f')
        shade=cv2.resize(rng.standard_normal((9,9),dtype='f'),(w,h),interpolation=cv2.INTER_CUBIC)
        base=rng.uniform(9.,245.,3)
        if rng.random()<.35:base=np.full(3,rng.uniform(20.,215.))
        paint=(base+shade[:,:,None]*rng.uniform(0,32)).clip(0,255)
        edge=cv2.GaussianBlur(fg,(7,7),rng.uniform(.2,1.8))[:,:,None]
        shadow=np.roll(cv2.GaussianBlur(fg,(11,11),3.),(5,-4),axis=(0,1))
        out=out*(1-.27*shadow[:,:,None])*(1-edge)+paint*edge
    return np.uint8(np.clip(out,0,255)),layer
def loose16(bg,rng,loose,center,radius,dmin,dmax):
    a=rng.uniform(0,2*np.pi)
    loc=center+np.array([np.cos(a),np.sin(a)])*radius*rng.uniform(dmin,dmax)
    w=rng.uniform(.17,.60)*radius
    brick=random_piece16(rng,loose)
    return draw15(bg,material16(rng,brick),loc,w,rng.uniform(0,360))
def crowd16(rng,items,number,loose,small=False):
    center=np.full(2,192.)+rng.uniform(-52,52,2)
    scale=rng.uniform(65,138)if small else rng.uniform(123,323)
    bg=plate15(rng,rng.random()<.78)
    for _ in range(int(rng.integers(4,15))):loose16(bg,rng,loose,center,scale,.26,1.19)
    obj=random_piece16(rng,items[number])
    m=draw15(bg,obj,center,scale,rng.uniform(-180,180))
    cover=np.zeros_like(m)
    for _ in range(int(rng.integers(0,6))):cover|=loose16(bg,rng,loose,center,scale,.32,1.)
    return tone16(rng,bg),m,cover
def dual16(rng,items,i,same,loose):
    mate=int(rng.choice([k for k in same if i!=k]))
    bg=plate15(rng,rng.random()<.53)
    for _ in range(int(rng.integers(0,8))):loose16(bg,rng,loose,np.array([192.,192.]),166,.35,1.65)
    a=rng.uniform(-np.pi,np.pi)
    if rng.random()<.25:a=rng.choice([0.,np.pi])
    d=np.array([np.cos(a),np.sin(a)])*rng.uniform(76.,112.)
    center=np.array([192.,192.])+rng.uniform(-16.,16.,2)
    p=draw15(bg,random_piece16(rng,items[i]),center+d,rng.uniform(116.,185.),rng.uniform(-180,180))
    q=draw15(bg,random_piece16(rng,items[mate]),center-d,rng.uniform(116.,185.),rng.uniform(-180,180))
    return tone16(rng,bg),[(i,p,q),(mate,q,np.zeros_like(q))]
def reduced16(m):
    return np.uint8(np.rint(255*cv2.resize(m.astype('f'),(96,96),interpolation=cv2.INTER_AREA)))
def synth16(split):
    assert split in ('dev','train')and not LOCK16.exists()
    original,items,pool=resource16(split)
    types=entities15(split)
    home=D16/split;home.mkdir(exist_ok=True)
    records=[];seen=[];summary=Counter();tot=Counter()
    start=perf_counter()
    for i,(kind,n)in enumerate(types):
        same=[k for k in items if types[k][0]==kind]
        rng=np.random.default_rng(PLAN16['seed']+(340000 if split=='dev'else 0)+37*i)
        file=home/f'{i:03}.npz'
        if i in original:
            for a,b in original[i]:seen.append(hashlib.sha256(a.tobytes()).hexdigest())
        if not file.exists():
            images=[];targets=[];masks=[];order=[];tags=[]
            def add(rgb,triples,key):
                for ix,whole,cover in triples:
                    assert whole.dtype==bool and cover.dtype==bool
                    visible=whole&~cover
                    masks.append(np.stack([reduced16(m)for m in (visible,whole,cover)]))
                    targets.append(ix);order.append(len(images));tags.append(key)
                images.append(rgb)
            if kind=='scan':
                for j,(im,mm)in enumerate(original[i]):
                    add(im,[(i,mm,np.zeros_like(mm))],'photo')
                    for form in ('rods','blocks'if j%2 else 'lobes'):
                        changed,cov=wrap16(rng,im,mm,form,pool)
                        add(changed,[(i,mm,cov)],form)
            for j in range(10 if kind=='scan'else 7):
                a,m,v=crowd16(rng,items,i,pool,j%4==2)
                add(a,[(i,m,v)],'crowd')
                if j%2==0:
                    im,cov=wrap16(rng,a,m,random_piece16(rng,['rods','lobes','blocks']),pool)
                    add(im,[(i,m,cov|v)],'crowded_cover')
            for j in range(6 if kind=='scan'else 4):
                a,links=dual16(rng,items,i,same,pool);add(a,links,'switch')
            m=np.zeros((384,384),bool)
            add(tone16(rng,plate15(rng,True)),[(i,m,m)],'empty')
            with file.open('xb')as dest:np.savez(dest,images=np.stack(images),masks=np.stack(masks),source=np.int32(order),
                      tags=np.array(tags),request=np.int32(targets))
        with np.load(file,allow_pickle=False)as f:
            r=f['masks'];desc=f['tags']
            assert np.all(r[:,0]<=r[:,1])
            assert len(r)==len(desc)==len(f['request'])==len(f['source'])
            assert f['source'].max()+1==len(f['images'])
            summary.update(kind+'_'+s for s in desc)
            tot['images']+=len(f['images']);tot['requests']+=len(r)
            tot['significantly_hidden']+=int(((r[:,1].astype('i')-r[:,0]).sum((1,2))>.15*r[:,1].sum((1,2))).sum())
        records.append(sha09(file))
        if i==0 or (i+1)%50==0:print(split,i+1,dict(tot),round(perf_counter()-start,1),flush=True)
    assert len(set(seen))==len(seen)
    frozen_file(D16/(split+'.json'),dict(plan=sha09(D16/'basis.json'),groups=records,original=sorted(seen),counts=dict(summary),total=dict(tot)))
    print('done',split,len(seen),dict(tot),flush=True)
def scene16(split,i):
    assert split in ['dev','train']
    path=D16/split/f'{i:03}.npz'
    book=read09(D16/(split+'.json'))
    assert book['plan']==sha09(D16/'basis.json')and book['groups'][i]==sha09(path)
    with np.load(path,allow_pickle=False)as data:return dict(data)
if __name__=='__main__':
    cv2.setNumThreads(1)
    frozen_file(D16/'basis.json',choices16())
    for s in sys.argv[1:]:synth16(s)
    if all((D16/(s+'.json')).is_file()for s in ['train','dev']):
        lhs,rhs=[set(read09(D16/(s+'.json'))['original'])for s in ['train','dev']]
        assert not lhs&rhs and len(lhs)==983 and len(rhs)==160
