"""Separate exploratory study. Train an additional segmentation head using official training groups only."""
from sources09 import *
from more09 import C9
from parts09 import load_group
from rf09 import load9,infer9,normalize,cuda
from align09 import torch,F
from build03 import real_parts
def records():
    base=R/'target_v50'
    assert sha09(base/'scenes.json')==read09(base/'data-frozen.json')['files']['scenes.json']
    split={s:[] for s in ('train','selection','calibration')}
    for rec in read09(base/'scenes.json'):
        if rec['kind'] not in ('real','background'):continue
        assert rec['source_sequence'].startswith('train/')
        split[rec['role']].append(rec)
    groups=[{r['source_sequence'] for r in rows} for rows in split.values()]
    assert len(set.union(*groups))==sum(map(len,groups))==120
    return split
def mobile(role):
    root=R/'target_v50'
    bank=[];bg=[]
    for rec in records()[role]:
        p=root/rec['image'];q=root/rec['masks']
        assert sha09(p)==rec['image_sha256'] and sha09(q)==rec['masks_sha256']
        im=cv2.imread(str(p))[:,:,::-1].copy()
        with np.load(q,allow_pickle=False) as a:mask=a['full'].astype('uint8')
        assert mask.shape==im.shape[:2]
        if rec['kind']=='real':
            assert mask.any()
            bank.append((im,mask))
        else:
            assert not mask.any()
            bg.append(im)
    return bank,bg
def tight(image,m):
    x,y,w,h=cv2.boundingRect(m)
    return np.ascontiguousarray(image[y:y+h,x:x+w]),m[y:y+h,x:x+w].copy()
def place(screen,img,m,cx,cy,size,angle,rng):
    H,W=m.shape
    mat=cv2.getRotationMatrix2D(((W-1)/2,(H-1)/2),angle,size/max(H,W))
    mat[:,2]+=[cx-W/2,cy-H/2]
    # Premultiplied coverage. The generator mask is never a model input.
    buf=np.concatenate([img*m[:,:,None],m[:,:,None]*255],2)
    work=cv2.warpAffine(buf,mat,(384,384))
    a=work[:,:,3:4].astype('f')/255
    shadow=cv2.GaussianBlur(a[:,:,0],(13,13),4)[:,:,None]
    screen*=1.-rng.uniform(.1,.4)*np.roll(shadow,(5,4),(0,1))
    screen*=1-a
    screen+=work[:,:,:3].astype('f')*rng.uniform(.72,1.28)
    return (a[:,:,0]>.5).astype('uint8')
def stage(obj,bg,items,rng):
    # Distractors and targets are sampled independently. The intended guide asks for a centered assembly.
    if rng.uniform()<.42:canvas=cv2.resize(bg,(384,384),interpolation=3).astype('f')
    else:
        col=rng.uniform(125,238)*rng.uniform(.80,1.12,3)
        canvas=cv2.resize(rng.normal(0,11,(7,7)).astype('f'),(384,384))[:,:,None]+np.float32(col)
    if rng.uniform()<.53:
        size=rng.uniform(16,40)
        dx,dy=rng.uniform(-40,40,2);rot=rng.uniform(-np.pi,np.pi)
        for i in range(-4,5):
            for j in range(-4,5):
                if max(abs(i),abs(j))<3 or rng.uniform()<.44:continue
                x=192+dx+size*1.7*(i*np.cos(rot)+j*np.sin(rot))
                y=192+dy+size*1.7*(-i*np.sin(rot)+j*np.cos(rot))
                if not (-40<x<424 and -40<y<424):continue
                for factor,tone in [(1.,22),(.47,209),(.19,30)]:
                    if factor<.5 and rng.uniform()<.12:break
                    pts=cv2.boxPoints(((x,y),(size*factor,size*factor),float(-np.rad2deg(rot))))
                    cv2.fillConvexPoly(canvas,np.int32(pts),(tone,tone,tone))
    sz=rng.uniform(95,267)
    center=192+rng.normal(0,rng.uniform(6,33),size=2)
    mask=np.zeros((384,384),np.uint8)
    n=rng.integers(2,9)
    front=rng.integers(0,4)
    for j in range(n+1):
        if j==n-front and obj is not None:
            mask=place(canvas,*obj,*center,sz,rng.uniform(-60,60),rng)
        else:
            r=rng.uniform(.33,.87)*sz+rng.uniform(0,32)
            angle=rng.uniform(0,2*np.pi)
            pos=center+[np.cos(angle)*r,np.sin(angle)*r]
            _,rgb,m=items[rng.integers(len(items))]
            s=rng.uniform(.14,.48)*sz
            oc=place(canvas,rgb,m,*pos,s,rng.uniform(-180,180),rng)
            mask*=1-oc
    scale=rng.uniform(.77,1.19,3)
    out=cv2.GaussianBlur(canvas,(5,5),rng.uniform(.40,1.55))
    out=out*scale+rng.normal(0,2.3,canvas.shape)
    return np.clip(out,0,255).astype('uint8'),mask
def clean_center(rgb,m):
    x,y,w,h=cv2.boundingRect(m)
    half=max(19,int(max(w,h)*1.05))
    trans=np.float32([[192/half,0,192-(x+w/2)*192/half],[0,192/half,192-(y+h/2)*192/half]])
    return cv2.warpAffine(rgb,trans,(384,384),borderMode=cv2.BORDER_REFLECT_101),cv2.warpAffine(m,trans,(384,384),flags=cv2.INTER_NEAREST)
def dataset(role):
    assert role in ['train','selection','calibration']
    if role=='calibration':assert (C9/'locked.json').exists()
    rng=np.random.default_rng(dict(train=900024,selection=900027,calibration=900028)[role])
    mb,bg=mobile(role)
    # Donor images are part of the original detector's training set. Split their use in this new experiment.
    pieces=[r for r in real_parts() if (int(r[0])%5=={'selection':1,'calibration':2}.get(role,-1)
        if role!='train' else int(r[0])%5 not in [1,2])]
    assert len(pieces)>=30
    def mix(item):
        return stage(item,bg[rng.integers(len(bg))],pieces,rng)
    for rgb,m in mb:
        yield cv2.resize(rgb,(384,384),interpolation=3),cv2.resize(m,(384,384),interpolation=0),'phone_full'
        yield *clean_center(rgb,m),'phone_guided'
        for _ in range(3):yield *mix(tight(rgb,m)),'phone_composite'
    for i in range(len(bg)):yield *mix(None),'loose_only'
    if role=='calibration':return
    s='train' if role=='train' else 'dev'
    for cat in plan9[s]:
        rgb,ms,*_=normal_views(cat)
        for j in rng.choice(len(rgb),60,replace=False):
            yield *mix(tight(rgb[j],ms[j])),'mad_composite'
    for j in range(len(read09(D9/f'mesh-{s}.json'))):
        good,_,ids,item=load_group(s,j)
        for a,b in zip(good,ids):
            yield *mix(tight(a,np.uint8(b>0))),'cad_composite'
def encode_rgb(net,head,rgbs):
    with torch.no_grad():
        x=normalize(rgbs)
        m,t=infer9(net,head,x)
        a=F.avg_pool2d(cuda(np.stack(rgbs)).permute(0,3,1,2)/255,4)
        return torch.cat([F.avg_pool2d(m,2),a],1),t
def pack_frames(net,head,role):
    folder=C9/role;folder.mkdir(exist_ok=True)
    records=[];todo=[]
    def output(i,batch):
        name=f'part-{i:04}.npz'
        dest=folder/name
        if not dest.exists():
            rgbs,masks,types=zip(*batch)
            z=[encode_rgb(net,head,list(rgbs[k:k+8])) for k in range(0,len(rgbs),8)]
            obs,tok=[torch.cat(s).half().cpu().numpy() for s in zip(*z)]
            m=np.array([cv2.resize(v.astype('f'),(96,96),interpolation=3) for v in masks],dtype='f2')
            with dest.open('xb') as f:np.savez(f,obs=obs,token=tok,target=m,group=np.array(types))
        records.append([name,sha09(dest)])
        if i%7==0:print('scene',role,i,flush=True)
    count=Counter()
    for sample in dataset(role):
        count[sample[2]]+=1
        todo.append(sample)
        if len(todo)==64:output(len(records),todo);todo=[]
    if todo:output(len(records),todo)
    note=dict(count=dict(count),records=records,source_hash=sha09(A/'clutterdata09.py'))
    path=folder/'cache.json'
    if path.exists():assert read09(path)==note
    else:save09(path,note)
    print(role,note['count'],flush=True)
if __name__=='__main__':
    assert not (C9/'locked.json').exists()
    cv2.setNumThreads(1);net,head=load9()
    for r in ['selection','train']:pack_frames(net,head,r)
