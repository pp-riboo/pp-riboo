"""Proposal in original image coordinates. Fixed geometry-only choice. Return a reversible ROI and suppress ambiguous unsupported guidance."""
from source67 import *
from target67 import restore,fields,torch,open_data
from observe28 import canvas28,image28,pred28,biggest28
from functools import lru_cache
FOLDER=S/'proposal'
RULE=dict(threshold=.50,sure=.65,sure_size=18,pad=.105,force_when_other=.062,force_when_small=.54,keep=.77,
    description='foreground only, select largest confident connected cluster; avoid reframing isolated large targets. Never assign a step from the crop box.')
@lru_cache(maxsize=1)
def load67():return restore()
@torch.inference_mode()
def field67(engine,arr):
    stack=image28(arr)
    scores=fields(engine.vision.net,load67(),torch.cat((stack,stack.flip(-1)),0))
    v,w=scores[:,:2].sigmoid().chunk(2)
    return ((v+w.flip(-1))*.5).cpu().numpy()
def rect(m):
    x,y,w,h=cv2.boundingRect(m.astype('u1'))
    return [x,y,x+w,y+h]
def select67(field):
    a,allmap=field
    low=np.uint8(a>RULE['threshold'])
    n,cc,st,ct=cv2.connectedComponentsWithStats(cv2.morphologyEx(low,cv2.MORPH_CLOSE,np.ones((3,3),'u1')),8)
    out=[]
    for lab in range(1,n):
        if st[lab,4]<RULE['sure_size']:continue
        m=(cc==lab)&(low>0)
        count=int((a[m]>RULE['sure']).sum())
        if count<RULE['sure_size']:continue
        v=float(a[m].mean())
        out.append((count*v*v,lab))
    if not out:return None
    out.sort(reverse=True)
    m=cc==out[0][1]
    x,y,r,b=rect(m);center=np.array([(x+r)*.5,(y+b)*.5])
    spread=max(r-x,b-y)
    # Keep fine nearby disconnected features, such as a rotor, with a well-supported component.
    close=(np.linalg.norm(ct-center,axis=1)<.54*spread)&(st[:,4]>2)
    close[0]=False
    obj=(m|close[cc])&(low>0)
    box=rect(obj)
    other=(allmap>.6)&(cv2.dilate(obj.astype('u1'),np.ones((7,7),'u1'))==0)
    return dict(box=box,confidence=round(float(a[obj].mean()),5),area=int(obj.sum()),other=int(other.sum()),
        competitor=round(float(out[1][0]/out[0][0]),4) if len(out)>1 else 0.,mask=obj)
def roi67(field,meta):
    v=select67(field)
    if not v:return dict(status='NO_TARGET',roi=[0,0,1,1],box=None,confidence=0.,automatic=False)
    off=np.float64(meta['offset']*2);scale=np.float64(meta['dimensions']*2)
    xy=((np.float64(v['box'])*4.-off)/scale).clip(0.,1.)
    w,h=meta['width'],meta['height']
    p,q=(xy[2:]-xy[:2])*[w,h];size=max(p,q)
    margin=np.array([RULE['pad']*size/w,RULE['pad']*size/h]*2)
    padded=(xy+margin*[-1,-1,1,1]).clip(0.,1.)
    small=size/max(w,h)<RULE['force_when_small']
    clutter=v['other']>max(42,RULE['force_when_other']*v['area'])
    if min(p,q)<18 or v['confidence']<RULE['keep']:status='UNCERTAIN'
    elif v['competitor']>.57:status='MULTIPLE'
    elif small or clutter:status='FOCUS'
    else:status='KEEP'
    return dict(status=status,roi=padded.round(7).tolist() if status=='FOCUS' else [0,0,1,1],box=xy.round(7).tolist(),
        proposal=padded.round(7).tolist(),confidence=v['confidence'],other=v['other'],area=v['area'],competitor=v['competitor'],automatic=False)
def crop67(rgb,roi):
    h,w=rgb.shape[:2]
    a,b,c,d=np.rint(np.float64(roi)*[w,h,w,h]).astype(int)
    if a<0 or b<0 or c>w or d>h or (c-a)<12 or (d-b)<12:raise ValueError('empty target')
    return rgb[b:d,a:c].copy(),[float(a/w),float(b/h),float(c/w),float(d/h)]
def review_keys():
    return [f'p{i:02}' for i in [*range(6,21),22]]+['s01','s02','s03','s04','s06']
def rawpic(k):
    assert k in review_keys()
    return ((P/'v66/rgb' if k[0]=='p' else S/'review')/(k+'.png')).read_bytes()
def vision():
    from query37 import initialize37
    from inspect47 import chosen47
    initialize37();return chosen47()
def plan():
    return dict(code=src('focus67','target67'),policy=RULE,model=filehash(S/'target/selected.json'),
        review={k:sha(rawpic(k)) for k in review_keys()},predefined='p06-p20,p22 replay 66. Additional s01 separated, s02 estimated truck-32, s03 alternate, s04 helicopter-33, s06 printed box alone. Do not count non-targets as a correct stage. No fit on these samples.')
def foreground():
    save(FOLDER/'rule.json',plan())
    engine=vision()
    ds=open_data('dev')
    outcomes={key:[]for key in ['original','trained']}
    for j in range(0,len(ds),10):
        b=np.stack(ds[j:j+10]);rgb=np.ascontiguousarray(b[:,:,:,:3])
        with torch.inference_mode():
            old=pred28(engine.vision,image28(rgb),True).cpu().numpy()
            new=field67(engine,rgb)
        for ix,(a,z) in enumerate(zip(old,new)):
            truth=cv2.resize(np.uint8(b[ix,:,:,3]==255),(96,96),interpolation=cv2.INTER_AREA)>0
            baseline=cv2.resize(biggest28(.58*a[1]+.42*a[0]).astype('u1'),(96,96),interpolation=cv2.INTER_AREA)>0
            hit=select67(z)
            for key,m in [('original',baseline),('trained',hit['mask']if hit is not None else np.zeros_like(truth))]:
                iou=(truth&m).sum()/max(1,(truth|m).sum())
                u,v,r,t=rect(m);u0,v0,r0,t0=rect(truth)
                cover=max(0,min(r,r0)-max(u,u0))*max(0,min(t,t0)-max(v,v0))
                box=cover/max(1,(r-u)*(t-v)+(r0-u0)*(t0-v0)-cover)
                outcomes[key].append([float(iou),box,bool(m.any())])
    results={}
    for k,r in outcomes.items():
        a=np.array(r);x=np.arange(len(a))%8
        results[k]=dict(mean=float(a[x!=7,0].mean()),box50=int((a[x!=7,1]>=.5).sum()),tiny50=int((a[x==1,1]>=.5).sum()),
                 dual50=int((a[(x==0)|(x==5),1]>=.5).sum()),spurious=int(a[x==7,2].sum()))
    save(FOLDER/'dev.json',results)
    print('development',results,flush=True)
    from inspect47 import read47
    photos=review_keys();meta=[read47(rawpic(k))for k in photos]
    out={}
    for j in range(0,len(meta),8):
        f=field67(engine,np.stack([v[0]for v in meta[j:j+8]]))
        for ix,r in enumerate(f):
            k=photos[j+ix];out[k]=roi67(r,meta[j+ix][1])
    save(FOLDER/'predictions.json',out)
    for k,r in out.items():print(k,r['status'],np.round(r['box'],2)if r['box']else'-',flush=True)
if __name__=='__main__':foreground()
