"""Pair a real visible part or CAD fragment with an isolated LDraw rendering in the corresponding view.
Calibrated information is used to construct targets and slices only. The RGB-only inference path never uses it.
"""
from catalog26 import *
from look23 import worker23,basis23
from grid24 import stack24
from frames20 import gray20
from types import SimpleNamespace as NS
import functools
PAIRS26=S26/'paired'
CUT26=96
@lru_cache(730)
def model26(key):
    x,t=local(key+'.dat')
    assert len(t)>0 and len(t)<500000
    return x,t
@lru_cache(72)
def position26(name):
    assert name in groups(role(name))
    return {n:(r,t)for n,r,t,quality in paths24(name)}
def pose26(n,row,k):
    # Row-vector convention. CAD y is down, lattice y up. Each step uses its actual scanner->compound pose.
    item=row['origin']
    u,v=position26(n)[item]
    g=grid24(item)
    e,K=poses24(n,k)
    return mobile_angle26(row,u,v,g,e,K)
def mobile_angle26(q,u,b,grid,e,K):
    stem=q['design']
    tree,wh,mid=canonical24(stem)
    heading=np.rint(Rotation.from_rotvec([0.,np.deg2rad(q['yaw']),0.]).as_matrix())
    lo=np.float64(q['lo']);hi=np.float64(q['hi'])
    avg=(lo+hi)*.5;avg[1]=lo[1]
    x,t=model26(stem)
    xyz=x*np.array([.4,-.4,-.4])-mid
    localpts=(xyz@heading.T/PITCH24+avg)*grid.scale
    pos=(localpts@grid.basis.T+grid.origin)@u+b
    observed=(pos-e[:3,3])@e[:3,:3]
    proj=observed@K.T
    assert proj[:,2].min()>0
    uv=(proj[:,:2]/proj[:,2:])*(EDGE24/1920.)
    return uv,-observed[:,2],t
def cad_angle26(x,t,pose,row):
    a=np.float32(row['rot']).reshape(3,3)
    xyz=x@a.T+np.float32(row['center'])
    view=(xyz@pose.basis.T)-pose.center
    xy=view[:,:2]*pose.rho/(pose.rho-view[:,2:])
    return xy*pose.scale+pose.offset,view[:,2],t
def assembly_angle26(m,meta):
    from look23 import project23
    proj=project23(m,basis23(*meta['angles']),576,meta['fraction'],meta['distance'])
    proj.offset+=np.float32(meta['shift']);proj.rho=meta['distance']
    return proj
def portrait26(shot,rng):
    uv,z,t=shot
    span=np.ptp(uv,axis=0);scale=158./max(1.e-4,float(span.max()))
    mid=(uv.max(0)+uv.min(0))*.5
    p=96.+(uv-mid)*scale
    xyz=np.column_stack((p,z*scale)).astype('f')
    tris=xyz[t]
    n=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    n/=np.linalg.norm(n,axis=1,keepdims=True).clip(1.e-6)
    n[n[:,2]<0]*=-1
    light=np.float32([rng.uniform(-.78,.78),rng.uniform(-.97,0.),rng.uniform(.56,1.0)])
    light/=np.linalg.norm(light)
    h=light+[0.,0.,1.];h/=np.linalg.norm(h)
    shine=59.*(n@h).clip(0.,1.)**29
    value=np.clip(rng.uniform(90.,215.)*(.42+.67*np.maximum(n@light,0.)+.09*n[:,2])+shine,9.,245.)
    colors=np.column_stack((value,np.full(len(t),251.),np.zeros(len(t)))).astype('u1')
    raw=worker23().render(192,p[t],z[t],colors,0)
    mask=raw[:,:,1]>0
    if int(mask.sum())<8:return None
    area=mask.sum()/(scale*scale)
    white=float(rng.uniform(150.,238.))
    matte=np.where(mask,raw[:,:,0],white).astype('u1')
    sigma=float(rng.uniform(.25,.85))
    matte=cv2.GaussianBlur(matte,(5,5),sigma)
    return NS(im=matte,mask=mask,area=float(area),scale=scale,mid=mid)
def compare26(m,raw):
    v,u=np.nonzero(m)
    if raw is None or not len(v):return 0.,0.,0.
    points=np.column_stack([u+.5,v+.5])
    ux=np.floor((points-raw.mid)*raw.scale+96.).astype('i')
    inside=((ux>=0)&(ux<=191)).all(1)
    xx=ux[inside]
    sample=cv2.dilate(raw.mask.astype('u1'),np.ones((7,7),'u1'))
    ratio=len(points)/max(1.,raw.area)
    fit=sample[xx[:,1],xx[:,0]].sum()/len(points)
    return round(float(ratio),4),round(float(fit),4),round(raw.area,3)
def crop26(rgb,m,rect=None,scale=CUT26):
    if rect is None:
        l,t,w,h=cv2.boundingRect(m.astype('u1'))
        right=l+w;bottom=t+h
    else:
        l,t=np.floor(rect[:2]).astype('i')
        right,bottom=np.ceil(rect[2:]).astype('i')
        l=max(0,l);t=max(0,t);right=min(rgb.shape[1],right);bottom=min(rgb.shape[0],bottom)
    sample=rgb[t:bottom,l:right]
    assert sample.size
    g=cv2.cvtColor(sample,cv2.COLOR_RGB2GRAY)
    mask=m[t:bottom,l:right].astype('u1')
    w=right-l;h=bottom-t
    f=scale*158./192/max(w,h)
    s=max(1,round(f*w));r=max(1,round(f*h))
    center=((scale-r)//2,(scale-s)//2)
    t,l=center
    edge=np.median(np.concatenate([g[0],g[-1],g[:,0],g[:,-1]]))
    array=np.zeros((2,scale,scale),'u1');array[0]=int(edge)
    array[0,t:t+r,l:l+s]=cv2.resize(g,(s,r),interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR)
    array[1,t:t+r,l:l+s]=cv2.resize(mask*255,(s,r),interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR)
    return array
def component26(split,n,j,fun=pose26):
    group=full24(split)[n];q=group['views'][j];k=q['key']
    im=read24(split,n,q,'rgb');ids=read24(split,n,q,'id')
    anchor=int(hashlib.sha256((str(SEED26)+'-'+n+'-'+k).encode()).hexdigest()[:12],16)
    rng=np.random.default_rng(anchor)
    for b in q['labels']:
        step=b['i'];r=group['rows'][step-1]
        if b['shape']is None:continue
        stem=norm26(b['shape'])
        m=ids==step
        assert int(m.sum())==b['area']
        model=portrait26(fun(n,r,k),rng)
        ratio,fit,area=compare26(m,model)
        a=crop26(im,m)
        yield NS(view=a,reference=None if model is None else model.im,
             stats=dict(photo=j,slot=step,symbol=stem,visible=b['area'],box=b['box'],full=area,observed_fraction=ratio,proportional_fit=fit))
def dense26(split,row,piece,i,j,mesh):
    image,z=readcad25(split,piece,i,j)
    pose=assembly_angle26(mesh,piece)
    rng=np.random.default_rng(piece['seed']+738)
    for k,(p,qty)in enumerate(zip(row['part'],piece['visible'],strict=True),1):
        if qty<64:continue
        m=z==k
        x,y,w,h=cv2.boundingRect(m.astype('u1'))
        if min(w,h)<5:continue
        assert m.sum()==qty
        stem=norm26(p['design'])
        loc=local(p['design'])
        model=portrait26(cad_angle26(*loc,pose,p),rng)
        ratio,fit,area=compare26(m,model)
        yield NS(view=crop26(image,m),reference=None if model is None else model.im,
                stats=dict(photo=j,slot=k,symbol=stem,visible=qty,box=[x,y,x+w,y+h],full=area,observed_fraction=ratio,proportional_fit=fit))
def showpair26(a):
    out=[]
    for u in a:
        gray,mask=u.view
        draw=gray.copy()
        draw[cv2.morphologyEx((mask>100).astype('u1'),cv2.MORPH_GRADIENT,np.ones((2,2),'u1'))>0]=250
        ref=np.zeros_like(draw)if u.reference is None else cv2.resize(u.reference,(CUT26,CUT26))
        canvas=np.full((CUT26+23,2*CUT26+3),220,'u1')
        canvas[:CUT26,:CUT26]=draw;canvas[:CUT26,CUT26+3:]=ref
        cv2.putText(canvas,'{} / {:.2f} / {:.2f}'.format(u.stats['symbol'],u.stats['observed_fraction'],u.stats['proportional_fit']),(2,CUT26+16),0,.38,20,1,cv2.LINE_AA)
        out.append(cv2.cvtColor(canvas,cv2.COLOR_GRAY2BGR))
    return stack24([out[j:j+4]for j in range(0,len(out),4)])
if __name__=='__main__':
    for n in ('0013','1336','1447_0342'):
        a=list(component26('train',n,5))
        print(n,len(a),np.median([x.stats['proportional_fit']for x in a]))
    a=[]
    for r,m,i,j in cad25('dev')[::16]:
        a+=list(dense26('dev',r,m,i,j,cook23(r['part'])))
    print(len(a),'cad min and quantiles fit',np.quantile([x.stats['proportional_fit']for x in a],[0,.01,.5]),'ratio',np.quantile([x.stats['observed_fraction']for x in a],[0,.5,.99,1.]))
