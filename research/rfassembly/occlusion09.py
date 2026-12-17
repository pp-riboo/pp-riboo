"""Deterministic controlled visibility pairs. Masks are for constructing/recording cases, never model features."""
from sources09 import *
from align09 import scenes,align,read_pose,rotation,torch,load9
from parts09 import load_group
from functools import lru_cache
def intervention(pair,mask,mode,seed):
    rgb0,rgb1=pair
    assert rgb0.shape==rgb1.shape==(384,384,3)
    rng=np.random.default_rng(seed)
    gt=np.uint8(mask>0)
    if mode=='clear':
        return pair,gt,np.zeros_like(gt),1.
    assert gt.any()
    yy,xx=np.where(gt)
    Y,X=np.ogrid[0:384,0:384]
    desired=rng.uniform(.23,.55)
    if mode=='crop':
        # Keep a square from a frame edge, target partly out of view. Do not give a padding cue.
        margins=np.array([xx.mean(),383-xx.mean(),yy.mean(),383-yy.mean()])
        k=int(np.argmax(margins))
        data=[xx,383-xx,yy,383-yy][k]
        side=np.clip(int(np.quantile(data,desired)+.5),130,383)
        start=(int(np.clip(np.mean(yy if k<2 else xx)-side/2,0,384-side)))
        ox,oy=[(0,start),(384-side,start),(start,0),(start,384-side)][k]
        sel=np.s_[oy:oy+side,ox:ox+side]
        p=gt[sel].sum()/gt.sum()
        clip=[cv2.resize(a[sel],(384,384),interpolation=cv2.INTER_LINEAR) for a in pair]
        return clip,cv2.resize(gt[sel],(384,384),interpolation=0),np.zeros_like(gt),float(p)
    if mode=='hidden':
        changed=(rgb0!=rgb1).any(2)|(gt>0)
        a,b=np.where(changed)
        x0,x1=max(0,b.min()-9),min(384,b.max()+10)
        y0,y1=max(0,a.min()-9),min(384,a.max()+10)
        oc=np.zeros_like(gt);oc[y0:y1,x0:x1]=1
    else:
        assert mode=='partial'
        angle=rng.uniform(-np.pi,np.pi)
        co,si=np.cos(angle),np.sin(angle)
        t=(X-xx.mean())*co+(Y-yy.mean())*si
        z=-(X-xx.mean())*si+(Y-yy.mean())*co
        bound=np.quantile(t[yy,xx],desired)
        radius=max(22,int(np.abs(z[yy,xx]).max()+rng.uniform(6,27)))
        width=max(54,int(t[yy,xx].max()-bound+12),int(rng.uniform(60,145)))
        if seed%2:
            oc=np.uint8((t>=bound)&(t<bound+width)&(np.abs(z)<radius))
        else:
            # Rounded end on a simulated opaque obstruction.
            boundary=t-.42*(z/radius)**2*radius
            bound=np.quantile(boundary[yy,xx],desired)
            oc=np.uint8((boundary>=bound)&(boundary<bound+width)&(np.abs(z)<radius))
    color=rng.integers([40,35,25],[226,213,207],size=3)
    block=color.astype('f')+rng.normal(0,2.1,rgb0.shape).astype('f')+np.float32((Y-190)/11)[:,:,None]
    block=np.uint8(np.clip(block,0,255))
    pair=[np.where(oc[:,:,None]>0,block,b) for b in pair]
    if mode=='hidden':assert np.array_equal(pair[0],pair[1])
    remain=gt*(1-oc)
    return pair,remain,oc,float(remain.sum()/gt.sum())
def varied_real(split):
    ims,rows=scenes(split)
    bank=read_pose(split)
    rot=rotation(bank['p'][:,0])
    images=[];meta=[]
    for j,(i,refs,y,cat,mask) in enumerate(rows):
        if y!=1:continue
        if split=='test':assert (D9/'sealed.json').exists()
        ck=(rot[refs]*rot[i]).sum((1,2))
        r=refs[int(ck.argmax())]
        for k,mode in enumerate(('partial','crop')):
            pair,vis,occ,fraction=intervention([ims[r],ims[i]],mask,mode,300234+j*7+k)
            for label,img in enumerate(pair):
                images.append(img)
                meta.append(dict(category=cat,kind=mode,gt=vis*label,footprint=vis,block=occ,visible=fraction,
                        label=label,pair=j,source='real_derived',original=i,reference=r))
    return images,meta
def varied_mesh(split,index):
    good,bad,ids,record=load_group(split,index)
    images=[];meta=[]
    for j,r in enumerate(record['rows']):
        keys=['clear','partial','crop','hidden']
        if split=='train':
            keys=['clear',['partial','crop','partial','crop','hidden'][j%5]]
        for k,mode in enumerate(keys):
            a,b,c,p=intervention([good[j],bad[j]],ids[j]==r['target'],mode,50200+index*246+j*8+k)
            for label,img in enumerate(a):
                images.append(img)
                meta.append(dict(category=record['key'],kind=mode,gt=b*label,footprint=b,block=c,visible=p,
                         label=label,pair=j,source='CAD',target=r['target'],design=r['design']))
    return images,meta
def save_meta(name,meta):
    masks={}
    for field in ['gt','block','footprint']:
        masks[field]=np.stack([cv2.resize(r[field].astype('f'),(96,96),interpolation=3) for r in meta]).astype('f2')
    clean=[{k:v for k,v in r.items() if k not in masks} for r in meta]
    p=D9/f'{name}-truth.npz'
    if not p.exists():
        with p.open('xb') as f:np.savez(f,meta=json.dumps(clean),**masks)
def load_meta(name):
    with np.load(D9/f'{name}-truth.npz',allow_pickle=False) as f:
        return json.loads(str(f['meta'])),np.float32(f['gt']),np.float32(f['block']),np.float32(f['footprint'])
def examples():
    lines=[]
    for data in (varied_mesh('train',3),varied_mesh('train',26),varied_real('train')):
        ims,rows=data
        for kind in ('clear','partial','crop','hidden'):
            selection=[i for i in range(0,len(rows),2) if rows[i]['kind']==kind]
            if not selection:continue
            tiles=[]
            for j in (selection*3)[:3]:
                for di in (0,1):
                    im=cv2.resize(ims[j+di],(148,148),interpolation=3)
                    if di and rows[j+di]['gt'].any():
                        contour=cv2.findContours(cv2.resize(rows[j+di]['gt'],(148,148),interpolation=0),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                        cv2.drawContours(im,contour,-1,(250,237,3),1)
                    tiles.append(im)
            lines.append(np.hstack(tiles))
    cv2.imwrite(str(D9/'visibility-training.jpg'),np.vstack(lines)[:,:,::-1])
def process_partial(split,net,head):
    name=split+'-partial'
    ims,meta=varied_real(split)
    save_meta(name,meta)
    print(name,len(ims),np.quantile([r['visible'] for r in meta],[0,.1,.5,.9,1]),flush=True)
    if not (D9/f'{name}-pose.npz').exists():align(net,head,name,ims,[(i,[],None,r['category'],None) for i,r in enumerate(meta)])
if __name__=='__main__':
    net,head=load9();examples()
    for s in ['train','dev']:process_partial(s,net,head)
