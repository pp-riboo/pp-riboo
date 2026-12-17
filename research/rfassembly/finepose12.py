"""RGB contour refinement for a registered model. No camera annotations, answer sites or per-image fitting weights."""
from peel09 import parameters,surfaces
from pose09 import rotation,project,torch,F
import math
import generate as gr
import cv2,numpy as np
from functools import lru_cache

def runs12(xyz,meta,rgb,w=192,count=860):
    # Triangle index is rendered into 24 bits. A visible 3D edge sample can be back-projected without a depth sensor.
    idx=np.arange(1,len(xyz)+1,dtype=np.int32)
    colors=np.uint8((idx[:,None]>>np.array([0,8,16]))&255)
    view=gr.depth.render(w,xyz[:,:,:2],xyz[:,:,2],colors,0)
    tri=view.astype('i')@np.array([1,256,65536],dtype='i')
    attr=np.vstack([np.zeros((1,3),meta.dtype),meta])
    mask=attr[tri,0]
    shade=attr[tri,1].astype('f')/210.
    shaded=rgb[mask]/255.*shade[:,:,None]
    img=np.concatenate([shaded,(tri>0)[:,:,None].astype('f')],axis=2)
    # Correspondences are sampled along regularized normals, between adjacent pixel centres.
    smooth=cv2.GaussianBlur(img,(3,3),.86)
    dx=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3)
    dy=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)
    parts=[]
    for ax in [0,1]:
        # Across columns, then across rows.
        if ax==0:
            a,b=np.s_[:,0:-1],np.s_[:,1:]
        else:a,b=np.s_[0:-1,:],np.s_[1:,:]
        outer=(mask[a]==0)^(mask[b]==0)
        different=mask[a]!=mask[b]
        dist=np.linalg.norm(img[a][:,:,:3]-img[b][:,:,:3],axis=2)
        yy,xx=np.nonzero(different | (dist>.10))
        if not len(yy):continue
        pt=np.stack([xx,yy],1)
        e=np.float32([1-ax,ax])
        z0=tri[a][yy,xx];z1=tri[b][yy,xx]
        front=z0>0
        j=np.where(front,z0,z1)-1
        n=outer[yy,xx]
        dif=img[b][yy,xx]-img[a][yy,xx]
        # Select the strongest gradient channel of the silhouette or rendered color.
        gx=(dx[a][yy,xx]+dx[b][yy,xx])*.5
        gy=(dy[a][yy,xx]+dy[b][yy,xx])*.5
        chan=np.where(n,3,np.argmax(gx[:,:3]**2+gy[:,:3]**2,axis=1))
        line=np.arange(len(yy))
        normal=np.stack([gx[line,chan],gy[line,chan]],axis=1)
        normal*=np.where(normal[:,ax:ax+1]<0,-1.,1.)
        normal+=e*.25
        normal/=np.linalg.norm(normal,axis=1,keepdims=True).clip(min=.001)
        normal=np.where((normal[:,ax:ax+1]>.4),normal,e)
        base=pt+.5+e*.5
        # Exact perspective-correct inverse Z at the nearer pixel centre, moving half a pixel to the edge.
        touch=pt+.5+e*(~front)[:,None]
        poly=xyz[j]
        delta=poly[:,1:]-poly[:,0:1]
        p=touch-poly[:,0,:2]
        det=delta[:,0,0]*delta[:,1,1]-delta[:,1,0]*delta[:,0,1]
        den=np.where(abs(det)>.000001,det,1)
        u=(p[:,0]*delta[:,1,1]-p[:,1]*delta[:,1,0])/den
        v=(p[:,1]*delta[:,0,0]-p[:,0]*delta[:,0,1])/den
        inv=poly[:,0,2]+u*delta[:,0,2]+v*delta[:,1,2]
        depth=1./np.clip(inv,.775,1.3)
        weight=np.where(n,1.18,np.where(different[yy,xx],.48,.16)+np.clip(dist[yy,xx]*1.4,0,.40))
        weight*=normal[:,ax].clip(min=.2)
        parts.append(np.column_stack([base,normal,depth,weight,dif,meta[j,0]]))
    lines=np.zeros((count,11),'f')
    if parts:
        data=np.vstack(parts)
        use=(data[:,:2].min(1)>=1.5)&(data[:,:2].max(1)<w-1.5)
        data=data[use]
        if len(data)>count:
            # Stratified without replacement. The same template always gives the same sampling.
            p=data[:,5].copy()
            p/=p.sum()
            data=data[np.random.default_rng(71379).choice(len(data),count,p=p,replace=False)]
        lines[:len(data)]=data
    return lines
def screen12(points,angles,width=192):
    mat=rotation(angles)
    uv,_=project(points,mat,.36)
    lo,hi=uv.amin(1),uv.amax(1)
    centre=(lo+hi)/2
    f=angles[:,5]*width/(hi-lo).amax(1)
    origin=(1+angles[:,3:5])*width/2-centre*f[:,None]
    return origin,f[:,None]/.36
def repro12(origin,f,rays,angles):
    q=rays@rotation(angles)
    return origin[:,None]+(f[:,None]*q[:,:,:2]*q.new_tensor([1.,-1.]))/(1.-q[:,:,2:]).clamp(min=.2)
def samples12(ref,pose,points):
    c,f=screen12(points,pose)
    ray=(ref[:,:,:2]-c[:,None])/f[:,None]*ref.new_tensor([1.,-1.])
    depth=ref[:,:,4:5]
    world=torch.cat([ray*depth,1.-depth],2)@rotation(pose).transpose(1,2)
    return c,f,world
def measure12(image,ref,location,offset,slope,span,known=True):
    normal=ref[:,:,2:4]
    xy=location[:,:,None,:]+normal[:,:,None,:]*offset[None,None,:,None]
    hi=xy+slope*normal[:,:,None,:];lo=xy-slope*normal[:,:,None,:]
    g=torch.cat([hi,lo],2)*(2./image.shape[-1])-1
    a,b=F.grid_sample(image,g,mode='bilinear',padding_mode='border',align_corners=False).chunk(2,dim=-1)
    diff=(a-b).permute(0,2,3,1)
    # Favor an aligned silhouette and changes of the expected material. For neutral CAD no albedo is expected.
    ink=ref[:,:,6:9]
    boundary=ref[:,:,9:10]
    strength=diff[:,:,:,:3].norm(dim=3)
    direction=(ink[:,:,None]*diff[:,:,:,:3]).sum(3)/(.045+ink.norm(dim=2,keepdim=True))
    edge=(strength/(strength+.18)).clamp(0,1)
    silhouette=boundary*diff[:,:,:,3]
    stop=(a[:,4]+b[:,4]).clamp(0,1)
    central=torch.minimum(a[:,3],b[:,3]).clamp(0,1)
    on=((direction/(.1+strength)).clamp(-1.,1.) if known else 0.)
    contour=(.52*edge+.52*silhouette).clamp(0,1.1)
    inside=edge*(.4+.6*central)*(.85+.52*on)
    mass=torch.where(boundary.abs()>.5,contour,inside)
    mass=mass*(1.-.87*stop)
    # Strong, unambiguous correspondences receive the most weight.
    center=offset.square()/(2*span**2)
    score=(mass*9.-center).softmax(-1)
    tau=(offset*score).sum(2)
    response=(mass*score).sum(2)
    uncertainty=(score*((offset-tau[:,:,None])/span)**2).sum(2)
    reliability=(response-.12).clamp(0,1)/(1.+1.9*uncertainty)
    edge_weight=(1.-(2*location/image.shape[-1]-1).abs().amax(2)).mul(16).clamp(0,1)
    w=ref[:,:,5]*reliability*edge_weight
    return tau,w,response
def estimate12(key,obs,cover,photos,initial,known=True,mult=1.,radius=1.,count=860):
    assert len(photos)==len(initial)
    verts,t,n,rgb,ids,points=surfaces(key)
    b=len(initial)
    pose=initial[:,:6]
    raw=np.stack([runs12(x,a,rgb,count=count)for x,a in parameters(key,pose)])
    ref=torch.as_tensor(raw,device=pose.device)
    origin,f,xyz=samples12(ref,pose,points)
    data=torch.as_tensor(np.stack(photos),device=pose.device).permute(0,3,1,2).float()/255.
    img=F.avg_pool2d(data,2)
    image=torch.cat([img,F.interpolate(torch.cat([obs[:,:1],cover],1).float(),size=(192,192),mode='bilinear',align_corners=False)],1)
    current=torch.zeros((b,6),device=pose.device)
    eye=torch.eye(6,dtype=pose.dtype,device=pose.device)
    def get(delta):
        a=pose[:,:3]+delta[:,:3]*pose.new_tensor([3.7,3.7,2.8])
        c=origin+delta[:,3:5]*4.
        z=f*torch.exp(.05*delta[:,5:])
        return a,c,z
    def transform(delta):
        a,c,z=get(delta)
        return repro12(c,z,xyz,a)
    diagnostic=[];history=[]
    for index,(extent,nstep,slope,temp)in enumerate([(6.,13,1.8,3.4),(4.5,13,1.45,2.6),(3.,13,1.,1.65),(2.,11,.85,1.1),(1.6,9,.71,.86)]):
        uv=transform(current)
        normal=ref[:,:,2:4]
        deriv=torch.stack([((transform(current+e*.012)-uv)*normal).sum(2)/.012 for e in eye],2)
        off=torch.linspace(-extent*radius,extent*radius,nstep,device=pose.device)
        tau,w,r=measure12(image,ref,uv,off,slope,temp*radius,known=known)
        # Reweighted least squares. Damp degenerate rotations and isolated high-error edges.
        z=deriv.transpose(1,2)
        base=w.sum(1).clamp(min=5)
        reg=(base*.026+1.5)[:,None,None]*eye
        delta=torch.zeros_like(current)
        for j in range(3):
            fit=(deriv@delta[:,:,None])[:,:,0]
            weight=w/(1+((tau-fit)/(temp*.75+.2))**2)
            jac=z*weight[:,None]
            lhs=jac@deriv+reg
            rhs=jac@tau[:,:,None]-.06*reg@current[:,:,None]
            delta=torch.linalg.solve_ex(lhs,rhs)[0][:,:,0]
        ratio=(2./delta.abs().amax(1,keepdim=True).clamp_min(2.)).clamp_max(1.)
        update=delta*ratio*mult
        current=(current+update).clamp(-2.7,2.7)
        diagnostic.append(torch.stack([(r*w).sum(1)/base,base,update.norm(dim=1)],1))
        ang,offset,zoom=get(current)
        ang=ang.clone();ang[:,1]=ang[:,1].clamp(-89.5,89.5)
        temp_pose=torch.cat([ang,torch.zeros_like(pose[:,3:5]),torch.ones_like(pose[:,5:6])],1)
        mean,s0=screen12(points,temp_pose)
        s=zoom/s0
        c=(offset-96.-(mean-96.)*s)/96.
        p=torch.cat([ang,c,s],1)
        history.append(p)
    diagnostic=torch.stack(diagnostic,1)
    history=torch.stack(history,1)
    assert torch.isfinite(history).all()and torch.isfinite(diagnostic).all()
    return history,diagnostic
@torch.no_grad()
def fine12(key,obs,c,photos,initial,known=True,both=False):
    out=[]
    for i in range(2 if both else 1):
        estimates,stats=estimate12(key,obs,c,photos,initial[:,i],known=known)
        out.append((estimates,stats))
    p=initial.clone()
    for i,(estimates,stats)in enumerate(out):p[:,i]=estimates[:,-1]
    return p,out
