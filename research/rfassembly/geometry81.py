"""Differential projected shape checks. Counterfactual poses are measurement probes, never legal build instructions."""
from lab81 import *
from query37 import model37
from geometry29 import raster29
from observe28 import canvas28
from surface38 import confidence34
from grade38 import MATCH38
from query37 import initialize37
from scipy.ndimage import binary_dilation
import math
# Weighted distances computed only from the real photo and a supplied manual step.
SIDE=576
def crop(x,a):return np.ascontiguousarray(x[a])
def pose(g,slots,operation):
    # Shift by a stud, or turn around the stud axis. Never rescale or recenter the assembly.
    out=NS(**vars(g))
    take=np.isin(g.owner,slots);ii=np.unique(g.t[take])
    out.x=g.x.copy()
    if operation.startswith('move'):
        delta={'moveR':[20,0,0],'moveL':[-20,0,0],'moveF':[0,0,20],'moveB':[0,0,-20]}[operation]
        out.x[ii]+=np.float32(delta)/g.diameter
    elif operation.startswith('turn'):
        theta=np.deg2rad(int(operation[4:]))
        c,s=np.cos(theta),np.sin(theta)
        rot=np.float32([[c,0,-s],[0,1,0],[s,0,c]])
        p=out.x[ii];center=(p.min(0)+p.max(0))*.5
        if len(slots)==1:
            ref=(np.float32(g.rows[int(slots[0])-1]['center'])-g.origin)/g.diameter
            if np.linalg.norm((center-ref)[[0,2]])*g.diameter<=5.:center=ref
        out.x[ii]=(p-center)@rot+center
        out.norm=g.norm.copy();out.norm[take]=out.norm[take]@rot
    else:raise ValueError(operation)
    return out
def edges(gray):
    f=gray.astype('f')
    x=cv2.Sobel(f,cv2.CV_32F,1,0,ksize=3)
    y=cv2.Sobel(f,cv2.CV_32F,0,1,ksize=3)
    return np.dstack([x,y])
def magnitude(x):
    if x.ndim==2:return np.abs(x)
    return np.sqrt(np.sum(x*x,axis=2)+1.e-8)
def visual(im):
    # Local contrast lifting, and a scale space that retains stud highlights.
    a=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    lum=cv2.createCLAHE(2.5,(10,10)).apply(a)
    v=edges(cv2.GaussianBlur(lum,(3,3),.58).astype('f'))
    strength=magnitude(v)
    grad=np.minimum(1.,strength/145.)
    phase=v/np.maximum(1.,strength)[...,None]
    ox,oy=phase.transpose(2,0,1)
    x=np.dstack([grad,grad*(ox*ox-oy*oy),grad*(2*ox*oy)])
    smear=cv2.GaussianBlur(x,(7,7),1.45)
    soft=cv2.GaussianBlur(x,(15,15),3.1)
    weight=(.20*x+.55*smear+.25*soft)
    return NS(x=weight,im=im.astype('f')/255.,strength=grad)
def surface(g,r,face):
    ids=np.where(face>=0,g.owner[face],0)
    n=g.norm@r
    n[n[:,2]>0]*=-1.
    n=n[face];n[ids==0]=0
    rgb=g.palette[ids]/255.
    # Trace boundaries and changes of surface direction, not arbitrary triangle seams.
    grad=np.zeros_like(ids,dtype='f');ox=np.zeros_like(grad);oy=np.zeros_like(grad)
    for dim in [0,1]:
        d=magnitude(n-np.roll(n,1,dim))
        act=np.maximum((ids!=np.roll(ids,1,dim)).astype('f')*.76,np.clip((d-.14)*1.17,0,1))
        act=np.maximum(act,np.roll(act,-1,dim))
        grad=np.maximum(grad,act)
        ox+=act*(1 if dim else -1)
    return NS(ids=ids,edge=grad.astype("f"),n=n,color=rgb,angle=ox.clip(-1.,1.))
def offset(v,base,ignore):
    # Allow a global sub-stud residual shift only from stationary surroundings.
    k=np.ones((15,15),'u1')
    keep=cv2.dilate(ignore.astype('u1'),k)==0
    model=base.edge*keep
    if model.sum()<45.:model=base.edge
    if model.sum()<45.:return (0,0)
    real=cv2.copyMakeBorder(v.x[:,:,0],8,8,8,8,cv2.BORDER_CONSTANT)
    scores=cv2.matchTemplate(real.astype("f"),model.astype("f"),cv2.TM_CCORR)/model.sum()
    grid=np.arange(-8,9)
    scores-=.0008*(grid[:,None]**2+grid[None,:]**2)
    y,x=np.unravel_index(scores.argmax(),scores.shape)
    return (int(y-8),int(x-8))
def match(z,v):
    return z.edge*(.77*v[:,:,0]+.23*z.angle*v[:,:,1])
def pull(im,dy,dx):return np.roll(im,(-dy,-dx),axis=(0,1))
def tone(base,img,ignore,g):
    # Estimate the real palette from other pieces in this specific photograph.
    pal=g.palette.copy()/255.
    dist=np.clip(.09+pal.mean(1)*.22,.12,.25)
    errors=[]
    for c,k in zip(*np.unique(g.palette[1:],axis=0,return_index=True)):
        k+=1;family=np.all(g.palette==c,axis=1)
        ok=family[base.ids]&(~ignore)&(base.edge<.20)&(base.ids>0)
        if ok.sum()<32:continue
        obs=img[ok]
        p=np.median(obs,axis=0)
        if magnitude((p-pal[k])[None,None])[0,0]>.65:continue
        changed=family & (np.arange(len(family))!=0)
        pal[changed]=p
        dist[changed]=np.clip(np.median(magnitude((obs-p)[None]))+.09,.105,.32)
    return pal,dist
def compare(old,alt,img,v,excluded,slots,pal,scale):
    # A mechanical hypothesis must explain evidence better on exactly the region that would change.
    here=np.isin(old.ids,slots)
    there=np.isin(alt.ids,slots)
    change=((old.ids!=alt.ids)|(magnitude(old.n-alt.n)>.45))&(here|there)
    valid=change&~excluded
    if valid.sum()<22:return None
    near=cv2.dilate(valid.astype('u1'),np.ones((5,5),'u1')).astype(bool)&~excluded
    o0=old.edge*near;a0=alt.edge*near
    o=o0*(1.-cv2.dilate(a0,None)*.97);a=a0*(1.-cv2.dilate(o0,None)*.97)
    vo=match(old,v)*near;va=match(alt,v)*near
    def means(heat,w):return float((heat*w).sum()/(w.sum()+.1))
    wo=means(vo,o);wa=means(va,a)
    score_o=float(vo.sum()/(o0.sum()+1.));score_a=float(va.sum()/(a0.sum()+1.))
    # Claimed new color must be distinguishable from normal. Restrict to internal faces.
    h=old.ids[valid];l=alt.ids[valid]
    c=img[valid];a_col=pal[h];b_col=pal[l]
    gap=np.linalg.norm(a_col-b_col,axis=-1)
    both=(h>0)&(l>0)&(gap>.165)
    def err(cols,ix):return np.minimum(np.linalg.norm(c-cols,axis=1)/scale[ix],3.2)
    diff=err(a_col,h)-err(b_col,l)
    chroma=float((diff*both).sum()/max(22,both.sum()))
    match_color=float(np.sum((diff>.64)&both)/max(20,both.sum()))
    opposite=float(np.sum((diff<-.64)&both)/max(20,both.sum()))
    count=int(valid.sum())
    conf=min(1.,np.sqrt(min(a.sum(),o.sum())/54.))
    edge=float((wa-wo)*conf)
    mass=min(1.,both.sum()/max(20.,.18*count))
    energy=.54*edge+.46*(score_a-score_o)+.155*chroma*mass
    # The peak stays on the expected surface, close to the verified difference.
    heat=np.zeros_like(old.edge)
    heat[valid]=np.maximum(diff*both,0)*.35
    heat+=va+.4*o*(1.-v[:,:,0])
    heat=cv2.GaussianBlur(heat,(15,15),3.)
    sel=here&near
    if not sel.any():return None
    y,x=np.unravel_index(np.where(sel,heat,-1).argmax(),sel.shape)
    return dict(gain=float(energy),edge=edge,all=float(score_a-score_o),actual=float(wa),absent=float(wo),
            color=chroma,plus=match_color,minus=opposite,coverage=float(mass),count=count,expected=int(here.sum()),
            point=[int(x),int(y)],difference=float(count/max(1,here.sum())),confidence=float(conf))
ACTIONS=['missing','moveR','moveL','moveF','moveB','turn90','turn-90','turn180']
def actions(stage,rgb,cam,all_groups=True):
    g=model37(stage)
    r,t,f=(cam[k][0,0]for k in ('rot','t','focal'))
    if confidence34(cam)[0]<.70:return []
    pic,meta=canvas28(rgb,SIDE)
    v=visual(pic)
    face=raster29(g,r,t,SIDE,f)
    base=surface(g,r,face)
    area=np.bincount(base.ids.ravel(),minlength=g.count+1)
    added=[int(n)for n in g.added];ignore=np.isin(base.ids,added)
    dy,dx=offset(v,base,ignore)
    aligned=pull(v.x,dy,dx);obs=pull(v.im,dy,dx)
    exclude=np.zeros((SIDE,SIDE),'u1');x,y=meta['offset'];a,b=meta['dimensions']
    exclude[y+3:y+b-3,x+3:x+a-3]=1
    exclude=pull(exclude,dy,dx)==0
    pal,scale=tone(base,obs,ignore,g)
    groups=[[n]for n in added if area[n]>=105] if len(added)<=5 else []
    if all_groups and len(added)>1 and area[added].sum()>=105:groups.append(added)
    data=[]
    for slots in groups:
        here=np.isin(base.ids,slots)
        xx,yy,w,h=cv2.boundingRect(here.astype('u1'))
        if min(w,h)<7:continue
        pad=int(min(240,max(55,max(w,h)*.67)))
        zone=np.s_[max(0,yy-pad):min(SIDE,yy+h+pad),max(0,xx-pad):min(SIDE,xx+w+pad)]
        x0=zone[1].start;y0=zone[0].start
        old=NS(**{k:q[zone]for k,q in vars(base).items()})
        for action in ACTIONS:
            moved=g if action=='missing'else pose(g,slots,action)
            other=raster29(moved,r,t,SIDE,f,slots if action=='missing'else())
            alt=surface(moved,r,other[zone])
            res=compare(old,alt,obs[zone],aligned[zone],exclude[zone],slots,pal,scale)
            if res is None:continue
            x,y=res['point']
            res['point']=[int((x+x0+.5)*384/SIDE),int((y+y0+.5)*384/SIDE)]
            res.update(slots=slots,hyp=action,dx=dx,dy=dy)
            data.append(res)
    return data
def probe(z):
    initialize37()
    for s in fetch(z):
        data=actions(s.stage,s.hi,s.pose)
        if not data:continue
        q=sorted(data,key=lambda x:-x['gain'])[:2]
        text=' '.join('%s.%s %.3f/%+.2f/%+.2f'%(x['slots'],x['hyp'],x['gain'],x['edge'],x['color'])for x in q)
        print(s.truth.step,s.truth.kind,text,flush=True)
if __name__=='__main__':
    for z in sys.argv[1:]:
        assert z in ('train','dev');probe(z)
