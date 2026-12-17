"""Local appearance witness. Reproject ONLY an intact train reference at a compatible angle.
Do not send reference pixels to any client. No new learning or scoring on holdout. Raw photos stay in RAM.
"""
from lab81 import *
from compare81 import start,front,initialize37,see37,fit38,confidence34,canvas28,model37
from geometry29 import raster29
from grade38 import MATCH38
from types import SimpleNamespace as NS
from functools import lru_cache
N=576
Q=V/'witness'
POLICY=dict(source='Only exact-step train normals. A separate audited step 41 final view may supply the unchanged front-side locality at 40, never a whole-image normal label. No evaluation or development photos in the bank.',
  geometry='Rasterize front faces and use perspective-correct ray/triangle intersection. Transfer each point through model coordinates to the other camera. Reject hidden or different physical owners. Exclude identical RGB and require nearby bearing, visible surface support and compatible exposure. Sparse evidence never certifies correct assembly.',
  release='Study of known training cases only. No tuning to historical holdout. Only loss of evidence or uncertainty may suppress a review. No new pass.',
  inputs='Local in-memory overlays from already anonymized Codex-built crops. No stored reference photos or feature vectors in exports.',automatic=False)
def geom(stage,cam,rgb):
    g=model37(stage);r,t,f=(cam[k][0,0]for k in ('rot','t','focal'))
    im=canvas28(rgb,N)[0];face=raster29(g,r,t,N,f)
    ids=np.where(face>=0,g.owner[face],0)
    pts=g.x@r+t
    img=im.astype('f')/255.
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    detail=gray.astype('f')-cv2.GaussianBlur(gray,(17,17),2.7).astype('f')
    edges=cv2.Sobel(gray,cv2.CV_32F,1,0)**2+cv2.Sobel(gray,cv2.CV_32F,0,1)**2
    edge=cv2.GaussianBlur(np.minimum(1.,np.sqrt(edges)/180.),(7,7),1.6)
    return NS(img=img,ids=ids,r=r,t=t,f=f,xyz=pts,face=face,stage=stage,
              uid=[None]+[a['uid']for a in g.rows],detail=detail,edge=edge)
def shifted(g,p,other,y,x):
    face=p.face[y,x]
    assert (face>=0).all()
    ray=np.column_stack([(x+.5-N*.5)/(N*.5*p.f),(y+.5-N*.5)/(N*.5*p.f),np.ones(len(y))])
    n=g.norm[face]@p.r;u=p.xyz[g.t[face,0]]
    den=(ray*n).sum(1)
    z=(u*n).sum(1)/np.where(abs(den)>1.e-7,den,1.)
    world=((ray*z[:,None]-p.t)@p.r.T)*g.diameter+g.origin
    alt=model37(other.stage)
    p2=((world-alt.origin)/alt.diameter)@other.r+other.t
    uv=p2[:,:2]*(other.f*N*.5/p2[:,2:].clip(.001))+N*.5
    return uv.astype('f')
def reference_set(e):
    bank=defaultdict(list)
    for s in fetch('train'):
        if s.truth.kind!='normal' or confidence34(s.pose)[0]<.84:continue
        bank[s.stage].append(geom(s.stage,s.pose,s.hi))
    # 41 photographs: the step is complete but the tyres are new. Constrain to the common unchanged neighbourhood.
    for key in ('n094','n095'):
        rgb=high(key);x=canvas28(rgb)[0][None]
        initialize37();o=see37(x,e.vision)
        cam=fit38(model37('truck-41'),x,o)
        if confidence34(cam)[0]>.84:bank['truck-40'].append(geom('truck-41',cam,rgb))
    return bank
def compare(g,p,ref):
    # Never use a query as its own template. Also reject very similar copies / JPEG re-encodes.
    dist=float(np.mean(abs(p.img[::4,::4]-ref.img[::4,::4])))
    if dist<.018 or p.r[:,2]@ref.r[:,2]<.86:return []
    mapping=np.array([ref.uid.index(u)if u in ref.uid else -1 for u in p.uid])
    if ref.stage!=p.stage:
        # Only use 3D surfaces that have not moved or changed in a later view.
        h=model37(ref.stage)
        for i in range(1,len(mapping)):
            if mapping[i]<1:continue
            a=g.rows[i-1];b=h.rows[mapping[i]-1]
            if not (a['uid']==b['uid']and a['design']==b['design']and a['color']==b['color']and
                    np.allclose(a['center'],b['center'])and np.allclose(a['rot'],b['rot'])):mapping[i]=-1
        if any(mapping[i]<1 for i in g.added):return []
    y,x=np.where(p.ids>0);n=p.ids[y,x]
    uv=shifted(g,p,ref,y,x)
    u=uv[:,0].astype(int);v=uv[:,1].astype(int)
    ok=(u>3)&(v>3)&(u<N-4)&(v<N-4)
    keep=np.where(ok&(mapping[n]==ref.ids[v.clip(0,N-1),u.clip(0,N-1)]))[0]
    context=keep[~np.isin(n[keep],g.added)]
    if len(context)<700 or len(keep)<.30*len(x):return []
    def sample(img,points):
        loc=points.reshape(-1,1,2)
        return np.concatenate([cv2.remap(img,t-.5,None,cv2.INTER_LINEAR)[:,0]for t in np.array_split(loc,1+len(loc)//27000)])
    # Exposure and residual translation calibrated only outside the probe.
    ix=context[::max(1,len(context)//5200)]
    seek=uv[ix];current=p.img[y[ix],x[ix]];best=(999.,0,0)
    for dy in range(-3,4):
        for dx in range(-3,4):
            re=sample(ref.img,seek+np.float32([dx,dy]))
            change=np.minimum(np.mean(abs(current-re),1),.25)
            cost=float(np.mean(change))+.00033*(dx*dx+dy*dy)
            best=min(best,(cost,dx,dy))
    cost,dx,dy=best
    if cost>.12:return []
    uv+=np.float32([dx,dy])
    img=sample(ref.img,uv[keep]);response=sample(ref.edge,uv[keep])
    highfreq=sample(ref.detail,uv[keep])
    now=p.img[y[keep],x[keep]];edge=p.edge[y[keep],x[keep]]
    detail=p.detail[y[keep],x[keep]]
    owner=n[keep];outside=~np.isin(owner,g.added)
    dark=np.quantile(now[outside],.2,axis=0)-np.quantile(img[outside],.2,axis=0)
    light=np.quantile(now[outside],.8,axis=0)-np.quantile(img[outside],.8,axis=0)
    adjusted=(img+np.clip(dark+(light-dark)*img,-.13,.13)).clip(0,1)
    differ=np.mean(abs(adjusted-now),1)
    chroma=np.mean(abs((adjusted-adjusted.mean(1,keepdims=True))-(now-now.mean(1,keepdims=True))),1)
    color=chroma+.42*differ
    area=np.bincount(p.ids.ravel(),minlength=g.count+1)
    relative=np.abs(edge-response)
    signal=np.minimum(color,.4)+.21*relative+.075*np.minimum(1.,abs(detail-highfreq)/24.)
    out=[]
    for k in g.added:
        part=owner==k
        if part.sum()<135 or part.sum()<.5*area[k]:continue
        inner=part&(response<.20)
        basefx=float(np.mean(signal[outside]))
        scale=max(.03,basefx)
        energy=float(np.mean(signal[part]))
        def mean(x):return round(float(np.mean(x)),4)
        record=dict(slot=int(k),n=int(part.sum()),fraction=round(float(part.sum()/area[k]),3),
            cost=round(cost,4),chroma=mean(chroma[part]),color=mean(color[part]),mean=round(energy,4),diff=mean(differ[part]),
            texture=mean(abs(detail[part])),intact=mean(abs(highfreq[part])),edge=mean(edge[part]),refedge=mean(response[part]),
            rise=mean(edge[inner])if inner.sum()>=42 else 0.,context=round(basefx,4),ratio=round(energy/scale,3))
        out.append(record)
    return out
def probe(s,rgb,bank):
    if s.stage not in bank or confidence34(s.pose)[0]<.84:return []
    g=model37(s.stage);p=geom(s.stage,s.pose,rgb)
    entries=sorted([q for ref in bank[s.stage]for q in compare(g,p,ref)],key=lambda t:t['cost'])
    picked={}
    for q in entries:picked.setdefault(q['slot'],q)
    return list(picked.values())
def main():
    e=start();bank=reference_set(e)
    print('bank',[(k,len(v))for k,v in bank.items()])
    for s in fetch('train'):
        if s.truth.step not in (9,11,12,16,40):continue
        rows=probe(s,s.hi,bank)
        print(s.truth.step,s.truth.kind,[(a['slot'],a['cost'],a['ratio'],a['color'],a['texture'],a['intact'],a['rise'])for a in rows],flush=True)
if __name__=='__main__':main()
