"""Subpixel contour correspondences and camera update. Own RGB-only implementation; no depth sensor or labeled edges."""
from geometry29 import *
S30=P/'v30'
SEED30=301155
FINE30=dict(window=184,extra=1.38,outline=425,interior=640,focus=FOCAL29,cycles=9,candidates=4,
            fit='Image gradients parallel to the rendered edge normal plus predicted foreground and surface discontinuities. Robust least squares on local rigid motion. Score without camera supervision.')
def blur30(x,a):
    return cv2.GaussianBlur(x,(0,0),a,borderType=cv2.BORDER_REPLICATE)
def sample30(a,uv):
    # uv is in continuous pixel coordinates; cv2.remap uses integer centers.
    uv=np.ascontiguousarray(uv-.5,dtype='f')
    return cv2.remap(a,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def vector30(x):
    return x/np.sqrt(np.maximum(1.e-10,np.sum(x*x,axis=-1,keepdims=True)))
def tensor30(values,smoothing=.9):
    # Structure tensor. Direction is sign-free because orange against blue can cross either way.
    a=blur30(values.astype('f'),smoothing)
    dx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3,scale=.125)
    dy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3,scale=.125)
    if dx.ndim==3:
        return np.stack([np.sum(dx**2,2),2.*np.sum(dx*dy,2),np.sum(dy**2,2)],2)
    return np.dstack((dx**2,2.*dx*dy,dy**2))
@lru_cache(12)
def pixels30(n):
    y,x=np.mgrid[:n,:n].astype('f')+.5
    return np.stack([x,y],axis=-1)
def window30(photo,data,i,settings=FINE30):
    box=np.float32(data['box'][i]).copy()
    box[2]=np.clip(box[2],.04,1.15)*settings['extra']
    n=settings['window'];k=.5*n/box[2]
    center=box[:2]
    unit=(pixels30(n)-.5*n)/k+center
    h,w=photo.shape[:2]
    pix=(max(h,w)*unit+np.float32([w,h]))*.5
    rgb=photo.astype('f')/255.
    target=sample30(rgb,pix)
    def fetch(a,p):
        return np.concatenate([sample30(chunk.transpose(1,2,0).astype('f'),p)for chunk in np.split(a,2)],-1)
    fields=fetch(data['combined'][i],(unit+1.)*96.)
    if data.get('zoom')is not None and bool(data['zoom'][i]):
        detail=data['focus'][i]
        sub=(unit-detail[:2])/detail[2]
        close=fetch(data['detail'][i],(sub+1.)*96.)
        strength=np.clip((.98-abs(sub).max(2,keepdims=True))*10.,0.,1.)*.64
        fields+=strength*(close-fields)
    v,entire,occ,line,quality=fields[:,:,:5].transpose(2,0,1)
    v=v.clip(0.,1.);occ=occ.clip(0.,1.)
    fg=.60*v+.40*entire.clip(0.,1.)
    mask=blur30(fg,1.04)
    normal=vector30(fields[:,:,5:])
    g=tensor30(target,.87)
    g=blur30(g,.51)
    # Standardize edge evidence only on the current query, without an external color reference.
    magnitude=np.sqrt(np.maximum(g[:,:,0]+g[:,:,2],0.))
    response=magnitude[mask>.35]
    level=max(.058,float(np.quantile(response,.84))if len(response)else .10)
    g=g/(level*level)
    return NS(side=n,scale=float(k),center=center.astype('d'),rgb=target,fg=fg,visible=v,shape=mask,
        cover=occ,quality=quality,normal=normal,line=line,structure=g,
        edge=blur30(line,.7),fx=settings['focus']*float(k),focal=settings['focus'],
        pp=np.float64([n*.5,n*.5])-center*float(k))
def reference30(g):
    num=np.arange(1,len(g.t)+1)
    assert num.max()<500000
    tag=np.stack((num%256,(num//256)%256,num//65536),1).astype('u1')
    return NS(mesh=g,colors=tag,tri=g.t,vertices=g.x,normals=g.norm,anchor=g.x[g.t[:,0]])
def projection30(model,q,R,T,drop=()):
    xyz=model.vertices@np.float32(R)+np.float32(T)
    z=xyz[:,2]
    assert z.min()>.006
    uv=xyz[:,:2]*(q.fx/z[:,None])+np.float32(q.pp)
    indices=model.tri;palette=model.colors
    if len(drop):
        cond=~np.isin(model.mesh.owner,list(drop))
        indices=indices[cond];palette=palette[cond]
        assert len(indices)
    render=worker23().render(q.side,uv[indices],1./z[indices],palette,0)
    face=render.astype('i')@np.int32([1,256,65536])-1
    mask=face>=0
    c=model.normals@np.float32(R)
    ids=np.where(mask,model.mesh.owner[face],0)if model.mesh.owner is not None else None
    dirs=c[face]
    ray=(pixels30(q.side)-np.float32(q.pp))/q.fx
    # Recover the interpolated camera depth from each visible triangle's plane, avoiding big-face center bias.
    plane=np.sum(c*xyz[model.tri[:,0]],1)
    den=(dirs[:,:,:2]*ray).sum(-1)+dirs[:,:,2]
    good=mask&(abs(den)>1.e-6)
    depth=np.where(good,plane[face]/np.where(good,den,1.),0.)
    depth=np.where(mask,np.clip(depth,z.min(),z.max()),0.).astype('f')
    n=np.where((dirs[:,:,2]>0.)[:,:,None],-dirs,dirs)
    n[:,:,2]*=-1.;n*=mask[:,:,None]
    return NS(mask=mask,face=face,depth=depth,norm=n,ids=ids)
def outline30(im):
    mask=im.mask.astype('u1')
    edge=mask>cv2.erode(mask,np.ones((3,3),'u1'))
    y,x=np.where(edge)
    field=blur30(mask.astype('f'),1.23)
    u=cv2.Sobel(field,cv2.CV_32F,1,0,ksize=3,scale=.125)[y,x]
    v=cv2.Sobel(field,cv2.CV_32F,0,1,ksize=3,scale=.125)[y,x]
    grad=np.stack([u,v],1)
    length=np.linalg.norm(grad,axis=1)
    keep=(length>.087)&(x>2)&(y>2)&(x+3<mask.shape[1])&(y+3<mask.shape[0])
    x=x[keep];y=y[keep]
    n=vector30(grad[keep])
    # Move from the innermost pixel center to the interpolated outline. n points towards the object.
    shift=((.50-field[y,x])/length[keep]).clip(-1.03,.48)
    uv=np.float32(np.column_stack([x,y])+.5)+shift[:,None]*n
    return uv,n,im.depth[y,x],np.ones(len(x),'f')
def interior30(im,t):
    mask=im.mask.astype('u1')
    ok=cv2.erode(mask,np.ones((5,5),'u1'))>0
    z=np.where(im.mask,im.depth-t[2],0.).astype('f')
    tensor=tensor30(z*8.,.82)+tensor30(im.norm,.82)*.65
    if im.ids is not None:
        branches=im.ids.astype('f')
        ix=np.where((cv2.erode(branches,None)!=cv2.dilate(branches,None))&ok)
        # Add a bounded, sign-free edge for a change of ownership. Never use the magnitude of a slot index.
        part=tensor30(branches,.77)
        value=part[ix]
        tensor[ix]+=value/(value[:,0:1]+value[:,2:3]+.00009)*.038
    a,b,d=tensor.transpose(2,0,1)
    gap=np.sqrt(np.maximum((a-d)**2+b*b,0))
    level=np.sqrt(np.maximum((a+d+gap)*.5,0))
    peak=(level>=cv2.dilate(level,np.ones((3,3),'u1'))*.89)
    y,x=np.where(ok&peak&(level>.114)&(gap>.32*(a+d)))
    angle=.5*np.arctan2(b[y,x],a[y,x]-d[y,x])
    n=np.column_stack([np.cos(angle),np.sin(angle)])
    uv=np.column_stack([x,y]).astype('f')+.5
    w=(level[y,x]*3.5).clip(.33,1.)
    return uv,n,im.depth[y,x],w
def correspondences30(frame,t,settings=FINE30):
    sets=[]
    for data,num,tag in [(outline30(frame),settings['outline'],1.),(interior30(frame,t),settings['interior'],0.)]:
        a,n,z,w=data
        if len(a)>num:
            keep=np.linspace(0,len(a)-1,num).astype(int)
            a,n,z,w=[v[keep]for v in data]
        sets.append([a,n,z,w,np.full(len(z),tag,'f')])
    return NS(**dict(zip(['uv','vec','z','weight','rim'],[np.concatenate(vals)for vals in zip(*sets,strict=True)],strict=True)))
def direction30(field,n):
    a,b,d=field.transpose(2,0,1)
    x,y=n.T
    return np.sqrt(np.maximum(0.,a*x[:,None]**2+b*(x*y)[:,None]+d*y[:,None]**2))
def ribbons30(q,pts,rad,prior):
    axis=np.arange(-rad,rad+1,dtype='f')
    pos=pts.uv[:,None]+pts.vec[:,None]*axis[None,:,None]
    gradient=direction30(sample30(q.structure,pos),pts.vec)
    response=gradient/(gradient+.41)
    span=pts.vec[:,None]*2.60
    left=sample30(q.shape,pos-span)
    right=sample30(q.shape,pos+span)
    # External edges must also agree with the orientation of the predicted silhouette.
    cross=(right-left).clip(0.,1.)
    clear=1.-sample30(q.cover,pos).clip(0.,1.)*.92
    ridge=sample30(q.edge,pos)
    rim=pts.rim[:,None]
    cell=(.60*response+.34*cross+.06*ridge)*(.31+.69*right)*(1.-.65*left)
    internal=(.85*response+.15*ridge)*(.33+.67*np.minimum(left,right))
    evidence=(rim*cell+(1.-rim)*internal)*clear
    # Locally peaked correspondences; discount a uniform response even on a high-contrast repeated texture.
    sigma=max(.8,rad*prior)
    nearest=np.exp(-.5*(axis/sigma)**2).astype('f')
    unit=np.maximum(0.,evidence-evidence.min(1)[:,None]*.81)
    likelihood=np.maximum(unit-.02,0.)**2.3*nearest
    mass=likelihood.sum(1).clip(.0001)
    move=(likelihood*axis).sum(1)/mass
    uncert=(likelihood*(axis-move[:,None])**2).sum(1)/mass
    rim=pts.rim
    weight=pts.weight*(.41+.59*rim)*unit.max(1)**1.5/(1.+uncert/(sigma*sigma))
    middle=evidence[:,rad]
    return NS(dx=move,weight=weight,agree=middle,edge=response[:,rad],spread=uncert,confidence=mass)
def differential30(q,pts,T):
    # d dot(uv,normal_2D) / d(camera-centred rotation,translation).
    ray=(pts.uv-q.pp)/q.fx
    p=np.column_stack([ray,np.ones(len(ray))])*pts.z[:,None]
    xy=pts.vec*(q.fx/pts.z[:,None].clip(.025))
    grad=np.column_stack([xy,-(xy*ray).sum(1)])
    return np.column_stack([np.cross(p-T,grad),grad])
def step30(q,pts,R,T,move,iteration):
    if len(pts.z)<20 or move.weight.sum()<2.5:return R,T,0.
    jac=differential30(q,pts,T)
    weight=move.weight.astype('d')
    H=jac.T@(jac*weight[:,None])
    target=jac.T@(move.dx*weight)
    damp=np.diag(H)*.040+np.float64([6.,6.,6.,35.,35.,10.])
    # Robust reweight to limit a single nearby unrelated silhouette.
    motion=np.linalg.solve(H+np.diag(damp),target)
    dev=np.abs(jac@motion-move.dx)
    reweight=weight/(1.+(dev/max(1.,.83*np.median(dev)+.35))**2)
    step=np.linalg.solve(jac.T@(jac*reweight[:,None])+np.diag(.44*damp),jac.T@(reweight*move.dx))
    step*=min(1.22,.09/max(1.e-8,np.linalg.norm(step[:3])),.1/max(.001,np.linalg.norm(step[3:])))
    rotation=R@cv2.Rodrigues(step[:3])[0].T
    t=T+step[3:]
    if t[2]<.52:return R,T,0.
    return rotation,t,float(np.linalg.norm(step))
