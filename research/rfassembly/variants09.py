"""Train-only matching interventions and blind evaluation derivatives. No crop metadata at inference."""
from occlusion09 import *
from register09 import pack9,load_oc,screen
from align09 import observe
from field09 import fields
def independent(pair,mask,kind,seed):
    # Content- and label-independent. A camera framing on the original 384x384 image,
    # or a simulated obstruction somewhere near the assembly.
    rng=np.random.default_rng(seed)
    m=np.uint8(mask>0)
    oc=np.zeros_like(m)
    if kind=='crop':
        side=int(rng.uniform(.53,.82)*384)
        dx,dy=rng.integers(0,384-side+1,2)
        axis=rng.integers(0,4)
        if axis==0:dx=0
        if axis==1:dx=384-side
        if axis==2:dy=0
        if axis==3:dy=384-side
        sel=np.s_[dy:dy+side,dx:dx+side]
        p=m[sel].sum()/max(1,m.sum())
        return [cv2.resize(a[sel],(384,384)) for a in pair],cv2.resize(m[sel],(384,384),interpolation=0),oc,float(p)
    assert kind=='partial'
    center=rng.integers(91,293,size=2).tolist()
    rect=(tuple(center),tuple(rng.integers([58,97],[128,242]).tolist()),float(rng.uniform(-80,80)))
    cv2.fillConvexPoly(oc,np.int32(cv2.boxPoints(rect)),1)
    # Softly textured nonuniform occluder; a control, not a real hand.
    block=cv2.resize(rng.normal(0,5,(5,5,3)).astype('f'),(384,384))+rng.integers(50,203,3)
    block=np.uint8(np.clip(block+rng.normal(0,1.8,block.shape),0,255))
    left=m*(1-oc)
    return [np.where(oc[:,:,None]>0,block,a) for a in pair],left,oc,float(left.sum()/max(1,m.sum()))
def blind(split):
    # Covers and camera offsets are sampled for ALL real negatives and positives.
    # Post hoc visibility bins never alter scores or mask the input.
    assert split in ('dev','test')
    if split=='test':assert (D9/'sealed.json').exists()
    images=[];meta=[]
    ims,rows=scenes(split)
    for j,(i,refs,y,cat,m) in enumerate(rows):
        if y==2:continue
        if m is None:m=np.zeros((384,384),'uint8')
        for v in range(4):
            kind=('partial','crop')[v%2]
            pair,gt,oc,p=independent([ims[i]],m,kind,735102+j*9+v)
            images.extend(pair)
            meta.append(dict(category=cat,source='blind',label=int(y),kind=kind,visible=p if y else None,
                             pair=j,original=i,gt=gt,footprint=gt,block=oc))
    return images,meta
def train_add():
    # More independent viewpoints / occluders on training photos only. Do not re-use validation cases.
    images=[];meta=[]
    ims,rows=scenes('train')
    poses=rotation(read_pose('train')['p'][:,0])
    for j,(i,refs,y,cat,m) in enumerate(rows):
        if y!=1:continue
        near=(poses[refs]*poses[i]).sum((1,2)).argsort(descending=True).cpu().tolist()
        for v in range(10):
            kind=('partial','crop')[v%2]
            ref=refs[near[(v//2)%4]]
            seed=284239+j*13+v
            choice=intervention if v<6 else independent
            pair,vis,oc,p=choice([ims[ref],ims[i]],m,kind,seed)
            if not (.06<=p):continue
            rng=np.random.default_rng(7703+seed)
            gain=rng.uniform(.86,1.18,(1,1,3))
            bias=rng.uniform(-10,11,(1,1,3))
            sigma=rng.uniform(.3,1.0)
            for y0,a in enumerate(pair):
                im=cv2.GaussianBlur(np.clip(a*gain+bias,0,255).astype('uint8'),(5,5),sigma)
                images.append(im)
                meta.append(dict(category=cat,source='additional',label=y0,kind=kind,visible=p,
                    pair=j,original=i,reference=ref,gt=vis*y0,footprint=vis,block=oc))
    return images,meta
def make_variant(net,head,occ,tag):
    assert tag in ['train-extra','dev-blind','test-blind']
    if tag=='test-blind':assert (D9/'sealed.json').exists()
    else:assert not (D9/'sealed.json').exists()
    if not (D9/f'visible-{tag}.npz').exists():
        images,meta=train_add() if tag=='train-extra' else blind(tag.split('-')[0])
        print(tag,len(meta),flush=True)
        save_meta(tag,meta)
        obs=observe(net,head,images);c=screen(occ,obs)
        v=pack9(tag,obs,c,[r['category'] for r in meta])
        print(tag,'observed',np.median(v),flush=True)
    fields(net,tag)
if __name__=='__main__':
    cv2.setNumThreads(1)
    net,head=load9();occ=load_oc()
    for tag in ['dev-blind','train-extra']:make_variant(net,head,occ,tag)
