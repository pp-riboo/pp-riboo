"""One RGB can be queried twice for different objects. All camera composites are marked as such."""
from library15 import *
from camera10 import frame_names,rgb,score_mask
from time import perf_counter
PICTURES15=S15/'images'
def source15():
    return dict(code=sha09(A/'pictures15.py'),checks=sha09(BOOK15),mesh=sha09(REF15/'basis.json'),
        generation='Procedural matte, grain, desk lines, marker tiles, loose objects and twin-component queries. Only the clean train/dev cutout masks of the corresponding split are used for synthesis. No customer backgrounds or test photos.')
def plate15(rng,mode):
    # A calibration board is simulated independently from the object, with no user marker or known pose map.
    shade=rng.uniform(.85,1.16,3)
    layer=cv2.resize(rng.uniform(-1,1,(7,7)).astype('f'),(384,384),interpolation=cv2.INTER_CUBIC)
    t=1 if mode else rng.choice(3)
    if t==1:
        board=np.full((650,650),236.,'f')
        cell=int(rng.integers(29,88))
        for j in range(9,640-cell,cell):
            for i in range(9,640-cell,cell):
                width=int(cell*rng.uniform(.65,.89))
                mask=np.zeros((6,6),'f')
                mask[1:5,1:5]=rng.integers(2,size=(4,4))
                board[j:j+width,i:i+width]=cv2.resize(mask,(width,width),interpolation=0)*203+24
        offset=rng.uniform(-80,80,2)+325
        source=np.float32([[62,62],[586,62],[62,586],[586,586]])
        delta=rng.uniform(-1,1,(4,2))*np.array([45.,70.])
        angle=rng.uniform(0,np.pi);a=np.cos(angle);b=np.sin(angle)
        dest=(source+delta-offset)@np.array([[a,b],[-b,a]])*rng.uniform(.57,1.12)+192
        h=cv2.getPerspectiveTransform(source,np.float32(dest))
        base=cv2.warpPerspective(board,h,(384,384),borderValue=float(rng.uniform(42,145)))
        base=base*rng.uniform(.72,1.11)
    elif t==2:
        y,x=np.ogrid[:384,:384]
        a=rng.uniform(-2,2)
        base=rng.uniform(52,183)+21*np.sin((y*np.cos(a)+x*np.sin(a))*.31+.82*layer)
        if rng.uniform()<.5:base=base+21*np.sin((x*np.cos(a)-y*np.sin(a))*.29)
    else:base=rng.uniform(48,223)
    return np.float32((base+layer*11)[:,:,None]*shade)
def tight15(im,mask):
    x,y,w,h=cv2.boundingRect(np.uint8(mask))
    assert min(w,h)>0
    alpha=np.float32(mask[y:y+h,x:x+w]>0)[:,:,None]
    return np.uint8(np.concatenate([im[y:y+h,x:x+w]*alpha,alpha*255],2))
def draw15(pic,obj,where,diam,rot):
    h,w=obj.shape[:2]
    M=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),rot,diam/max(w,h))
    M[:,2]+=where-[(w-1)/2,(h-1)/2]
    z=cv2.warpAffine(obj,M,(384,384),flags=cv2.INTER_LINEAR)
    m=z[:,:,3].astype('f')/255.
    shadow=cv2.GaussianBlur(m,(13,13),4)
    pic*=1.-.29*np.roll(shadow,(4,5),axis=(0,1))[:,:,None]
    pic*=1.-m[:,:,None];pic+=z[:,:,:3]
    return m>=.5
def distraction15(dst,rng,cut,width,center):
    a=rng.uniform(-np.pi,np.pi)
    where=center+np.array([np.cos(a),np.sin(a)])*(.63*width+rng.uniform(6,104))
    obj=cut[:]
    if rng.uniform()<.48:
        h,w=obj.shape[:2]
        k=int(rng.uniform(.18,.52)*min(w,h))
        if k>=8:
            i=int(rng.integers(0,w-k+1));j=int(rng.integers(0,h-k+1))
            obj=obj[j:j+k,i:i+k]
    return draw15(dst,obj,where,rng.uniform(21,79),rng.uniform(-180,180))
def compose15(rng,items,target,mode,pool,types):
    pair=mode=='switch'
    empty=mode=='empty'
    marker=mode=='markers'or (pair and rng.uniform()<.52)
    bg=plate15(rng,marker)
    if pair:
        # Two exactly paired queries share pixels and nuisance variables, but their 3D references differ.
        others=[i for i in types if i!=target]
        second=int(rng.choice(others))
        focus=rng.choice([0,1]);axis=rng.uniform(0,2*np.pi)
        direction=np.array([np.cos(axis),np.sin(axis)])
        mid=192+rng.uniform(-17,17,2)
        if focus:direction=-direction
        left,right=mid-direction*96,mid+direction*96
        a=draw15(bg,items[target][int(rng.integers(len(items[target])))],left,rng.uniform(132,187),rng.uniform(-50,50))
        b=draw15(bg,items[second][int(rng.integers(len(items[second])))],right,rng.uniform(132,187),rng.uniform(-50,50))
        a=a&~b
        targets=[target,second];masks=[a,b]
    else:
        center=rng.uniform(-41,41,2)+192
        size=rng.uniform(85,292)if mode!='clean'else rng.uniform(112,345)
        loose=int(rng.integers(3,10))if mode!='clean'else 0
        front=int(rng.integers(0,min(4,loose+1)))
        for j in range(loose-front):
            distraction15(bg,rng,pool[int(rng.integers(len(pool)))],size,center)
        obj=items[target][int(rng.integers(len(items[target])))]
        if empty:a=np.zeros((384,384),bool)
        else:
            a=draw15(bg,obj,center,size,rng.uniform(-90,90))
        for j in range(front):a&=~distraction15(bg,rng,pool[int(rng.integers(len(pool)))],size,center)
        targets=[target];masks=[a]
    if rng.uniform()<.21:
        gray=bg.mean(2,keepdims=True)
        bg=gray+rng.uniform(.05,.57)*(bg-gray)
    pix=cv2.GaussianBlur(bg,(5,5),rng.uniform(.3,1.22))
    pix=pix*(rng.uniform(.68,1.21)*rng.uniform(.86,1.13,(1,1,3)))
    pix=pix+rng.normal(0.,rng.uniform(1,5),pix.shape)
    p=np.uint8(pix.clip(0,255))
    return p,targets,masks
def gather15(split):
    examples=entities15(split)
    seen={};objects={};real={}
    for i,(group,k)in enumerate(examples):
        if group=='scan':
            assert role(k)==split
            images=[];objects[i]=[]
            for st in frame_names(k):
                q=rgb(k,st);m=score_mask(k,st)
                images.append((q,m));objects[i].append(tight15(q,m))
                h=hashlib.sha256(q.tobytes()).hexdigest()
                assert h not in seen
                seen[h]=i
            real[i]=images
        else:
            pack=bank15(split,i)['renders']
            objects[i]=[tight15(im,im[:,:,0]>0)for im in pack]
    return real,objects,sorted(seen)
def sample15(split):
    assert split in ('train','dev')and not LOCK15.exists()
    folder=PICTURES15/split
    folder.mkdir(exist_ok=True,parents=True)
    t=perf_counter()
    real,items,digests=gather15(split)
    pool=[v for objs in items.values()for v in objs[::3]]
    recipes={'scan':['clean']*3+['markers']*7+['messy']*4+['switch']*9+['empty']*2,
             'omr':['clean']*2+['markers']*2+['messy']*2+['switch']*3+['empty']}
    stats=Counter();logs=[];flags=Counter()
    for i,(family,code)in enumerate(entities15(split)):
        same=[a for a,(g,k)in enumerate(entities15(split))if g==family]
        rng=np.random.default_rng(PLAN15['seed']+(1 if split=='train'else 2)*99991+31*i)
        f=folder/f'{i:03}.npz'
        if not f.is_file():
            batch=[];request=[];masks=[];gloss=[];order=[]
            def add(im,query,gt,kind):
                for n,m in zip(query,gt):
                    assert im.shape==(384,384,3)and m.shape==(384,384)
                    request.append(n);gloss.append(kind)
                    order.append(len(batch))
                    masks.append(cv2.resize(m.astype('f'),(96,96),interpolation=cv2.INTER_AREA))
                batch.append(im)
            if family=='scan':
                for rgb0,seg0 in real[i]:add(rgb0,[i],[seg0],'photo')
            for v in recipes[family]:
                im,numbers,masks0=compose15(rng,items,i,v,pool,same)
                add(im,numbers,masks0,v)
            with f.open('xb')as out:np.savez(out,images=np.stack(batch),target=np.int32(request),source=np.int32(order),
                    mask=np.uint8(np.round(np.stack(masks)*255)),kind=np.array(gloss))
        with np.load(f,allow_pickle=False)as d:
            desc=d['kind'];index=d['source']
            assert len(index)==len(d['target'])==len(d['mask'])
            assert index[-1]+1==len(d['images'])
            assert np.all(d['mask'][desc=='empty']==0)
            flags.update({family+'_queries':len(index),family+'_images':len(d['images'])})
            stats.update(family+'_'+str(k)for k in desc)
        logs.append(sha09(f))
        if i==0 or (i+1)%55==0:print('generated',split,i+1,len(items),round(perf_counter()-t,2),flush=True)
    frozen_file(PICTURES15/(split+'.json'),dict(entries=logs,original=digests,total=dict(flags),counts=dict(stats),recipe=recipes,
        structure=sha09(REF15/(split+'.json')),basis=sha09(PICTURES15/'basis.json')))
    print(split,'raw photos',len(digests),dict(flags),flush=True)
@lru_cache(2)
def pictures15(split):
    assert split in ('train','dev')
    x=read09(PICTURES15/(split+'.json'))
    assert read09(PICTURES15/'basis.json')==source15()and x['basis']==sha09(PICTURES15/'basis.json')
    assert x['structure']==sha09(REF15/(split+'.json'))
    return x
def load_scene15(split,i):
    p=PICTURES15/split/f'{i:03}.npz'
    assert sha09(p)==pictures15(split)['entries'][i]
    with np.load(p,allow_pickle=False)as ar:return dict(ar)
if __name__=='__main__':
    cv2.setNumThreads(1)
    frozen_file(PICTURES15/'basis.json',source15())
    for split in sys.argv[1:]:sample15(split)
    if all((PICTURES15/(s+'.json')).exists()for s in ['train','dev']):
        assert not set(pictures15('train')['original'])&set(pictures15('dev')['original'])
