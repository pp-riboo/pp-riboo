"""RGB-only observations for camera fitting. No access to image identity, coordinates, target pose, or labels."""
from fit28 import *
from types import SimpleNamespace as NS
LAYOUT28=['visible','entire','cover','line','quality','nx','ny','nz']
def canvas28(rgb,size=384):
    assert rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3
    h,w=rgb.shape[:2];ratio=size/max(h,w)
    u,v=max(round(ratio*w),1),max(round(ratio*h),1)
    a=(size-u)//2;b=(size-v)//2
    dst=np.zeros((size,size,3),'u1')
    dst[b:b+v,a:a+u]=cv2.resize(rgb,(u,v),interpolation=cv2.INTER_AREA if ratio<1. else cv2.INTER_LINEAR)
    return dst,dict(width=w,height=h,size=size,offset=[a,b],dimensions=[u,v],scale=[u/w,v/h])
def image28(batch):
    assert batch.ndim==4 and batch.shape[1:]==(384,384,3)and batch.dtype==np.uint8
    return to_gpu28(batch)/255.
def pred28(model,images,flips=False):
    feeds=torch.cat([images,images.flip(3)],0)if flips else images
    raw=[]
    for d in feeds.split(16):
        p=dense28(model.net,model.branch,d)
        a=torch.cat([p[k].sigmoid()for k in LAYOUT28[:5]]+[p['normal']],1)
        raw.append(a)
    value=torch.cat(raw)
    if flips:
        x,y=value.chunk(2)
        reflected=y.flip(3)
        reflected[:,5]*=-1
        value=(x+reflected)*.5
        value[:,5:8]=unit28(value[:,5:8])
    return value
def biggest28(prob,threshold=.44):
    # Keep connected components near the main mass, allowing disconnected portions around an occluder.
    m=np.uint8(prob>=threshold)
    s=m.shape[0]
    assert m.shape==(s,s)
    if not m.any():return np.zeros_like(m,dtype=bool)
    u,v,b,c=cv2.connectedComponentsWithStats(m,8)
    area=b[1:,cv2.CC_STAT_AREA]
    primary=int(area.argmax())+1
    center=c[primary]
    scale=np.linalg.norm(b[primary,2:4])
    dist=np.linalg.norm(c-center,axis=1)
    ok=(b[:,4]>max(3.,.021*area.max()))&(dist<scale*.97)
    ok[0]=False;ok[primary]=True
    return ok[v]
def extent28(probs,threshold=.44):
    results=[];trusted=[]
    for p in probs:
        m=biggest28(p,threshold)
        v,u=np.where(m)
        if len(u)<16:
            results.append([0.,0.,.88]);trusted.append(False);continue
        coords=np.column_stack([u,v])
        lo,hi=np.quantile(coords,[.0025,.9975],axis=0)
        mid=(lo+hi+1.)/len(m)-1
        radius=max(5.,np.max(hi-lo)+1.)/len(m)
        results.append([*mid,radius]);trusted.append(True)
    return np.float32(results),np.bool_(trusted)
def search28(q):
    a=(.58*q[:,1]+.42*q[:,0]).cpu().numpy()
    b,ok=extent28(a)
    return torch.as_tensor(b,device=q.device),torch.as_tensor(ok,device=q.device)
def grid28(im,at):
    return F.grid_sample(im,at,padding_mode='zeros',align_corners=False)
def decode28(field,box):
    # Transform a detail estimate back into global square coordinates.
    size=field.shape[2]
    search=(plane28(size)[None]-box[:,None,None,:2])/box[:,None,None,2:3]
    return grid28(field,search),search.abs().amax(-1,keepdim=True).permute(0,3,1,2)
def combine28(q,zoom,sup,allow):
    base=q[:,1:2]>.5
    alt=zoom[:,1:2]>.5
    iou=(base&alt).sum((1,2,3))/(base|alt).sum((1,2,3)).clamp_min(1)
    safety=allow&(iou>.53)
    w=(.93-sup).mul(9.).clip(0.,1.)*safety[:,None,None,None]
    alpha=q.new_tensor([.72,.71,.58,.75,.74,.74,.74,.74])[None,:,None,None]
    mix=q+w*alpha*(zoom-q)
    mix[:,5:8]=unit28(mix[:,5:8])
    return mix,iou,safety
@torch.inference_mode()
def observe28(model,photos,flip=True):
    batch=np.stack([canvas28(im)[0]for im in photos])
    images=image28(batch)
    out=pred28(model,images,flip)
    b,ok=search28(out)
    detail=b.clone();detail[:,2]=(b[:,2]*1.52).clip(.16,1.19)
    zoom=grid28(images,plane28(384)[None]*detail[:,None,None,2:]+detail[:,None,None,:2])
    qs=pred28(model,zoom,flip)
    aligned,sup=decode28(qs,detail)
    m,iou,safe=combine28(out,aligned,sup,(b[:,2]<.65)&ok)
    recent,good=search28(m)
    return NS(base=out,detail=qs,combined=m,bbox=b,box=recent,center=detail,zoom=safe,iou=iou,stable=good)
def out28(q):
    def compress(x):return x.detach().cpu().numpy().astype('f')
    return dict(base=compress(q.base).astype('f2'),detail=compress(q.detail).astype('f2'),combined=compress(q.combined).astype('f2'),
        broad=compress(q.bbox),box=compress(q.box),focus=compress(q.center),zoom=compress(q.zoom),iou=compress(q.iou),stable=compress(q.stable))
@torch.inference_mode()
def many28(model,shots,batch=6):
    pieces=[]
    for j in range(0,len(shots),batch):
        pieces.append(out28(observe28(model,shots[j:j+batch])))
    return {k:np.concatenate([item[k]for item in pieces]) for k in pieces[0]}
def inspect28():
    data=open28('dev')
    seed25(SEED28);m=latest28()
    report={}
    for label,items in data.items():
        y=many28(m,[a[:,:,:3].copy()for a in items])
        goal=items[:,:,:,4]>127
        info={}
        for k in ('base','combined'):
            masks=np.stack([cv2.resize(a[1].astype('f'),(384,384))>.5 for a in y[k]])
            iou=(masks&goal).sum((1,2))/(masks|goal).sum((1,2)).clip(1)
            info[k]=dict(mean=round(float(iou.mean()),5),q=np.quantile(iou,[0,.10,.5,.9,1]).round(6).tolist(),
                over75=int((iou>=.75).sum()),over90=int((iou>=.9).sum()))
        report[label]=dict(views=len(y['box']),zooms=int(y['zoom'].sum()),found=int(y['stable'].sum()),metrics=info)
        print(label,report[label],flush=True)
    frozen_file(S28/'foreground-dev.json',dict(model=sha09(RESULT28),code=sha09(A/'observe28.py'),development=report,terms='Camera and generated development reference silhouettes, by photograph. This is not a measurement of pose or defect recall.'))
if __name__=='__main__':inspect28()
