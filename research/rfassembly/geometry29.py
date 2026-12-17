"""Calibrated pinhole geometry. Right-handed Y down, Z forward. Angles are never guessed from file metadata."""
from observe28 import *
from scipy.spatial.transform import Rotation
from look23 import basis23,project23,worker23
S29=P/'v29'
SEED29=291304
FOCAL29=1.516
BASIS29=dict(focal=FOCAL29,principal=[0.,0.],projection='centered letterbox, units half the longer edge, absolute focal length ~0.758*long edge from train-only cameras. Extrinsic R acts on row vectors. No known gravity.',seed=SEED29)
def f29(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def sphere29(n):
    i=np.arange(n)
    z=(i+.5)*2./n-1.
    angle=(np.pi*(3.-np.sqrt(5.)))*i
    r=np.sqrt(np.maximum(0.,1.-z*z))
    return np.column_stack((r*np.cos(angle),r*np.sin(angle),z))
@lru_cache(None)
def rotations29(n=388,m=18):
    z=sphere29(n);y=np.repeat(np.array([[0.,1.,0.]]),n,0)
    x=np.cross(y,z);x/=np.linalg.norm(x,axis=1,keepdims=True)
    y=np.cross(z,x)
    angles=(np.arange(m)[None]+(np.arange(n)[:,None]*.61319)%1)*math.tau/m
    c=np.cos(angles)[:,:,None];s=np.sin(angles)[:,:,None]
    x,y=x[:,None],y[:,None]
    q=np.stack([x*c+y*s,y*c-x*s,np.broadcast_to(z[:,None],(n,m,3))],-1).reshape(-1,3,3)
    assert np.allclose(np.linalg.det(q),1.,atol=1.e-7)
    return f29(q)
def exp29(w):
    # Rodrigues formula for row rotations. w is a tangent displacement, not a labeled pose.
    x,y,z=w.unbind(-1)
    t=torch.zeros_like(x)
    skew=torch.stack([t,-z,y,z,t,-x,-y,x,t],-1).reshape(*x.shape,3,3)
    a=w.norm(dim=-1,keepdim=True).clamp_min(1.e-8).unsqueeze(-1)
    b=torch.sinc(a/math.pi)
    c=.5*torch.sinc(.5*a/math.pi).square()
    return torch.eye(3,device=w.device)+b*skew+c*(skew@skew)
def tilt29(c,f=FOCAL29):
    radii=c.norm(dim=-1)
    a=torch.atan2(radii,torch.ones_like(radii)*f)
    move=a/radii.clamp_min(1.e-7)
    return exp29(torch.stack([c[...,1]*move,-c[...,0]*move,torch.zeros_like(move)],-1))
def project29(x,rot,shift,focal=FOCAL29):
    xyz=x@rot+shift[...,None,:]
    if torch.is_tensor(focal):focal=focal[...,None,None]
    return focal*xyz[...,:2]/xyz[...,2:].clamp_min(.025),xyz[...,2]
def square29(q):
    lower=q.amin(-2);upper=q.amax(-2)
    return torch.cat([.5*(lower+upper),.5*(upper-lower).amax(-1,keepdim=True)],-1)
def translation29(hull,rot,bbox,focal=FOCAL29,cycles=4):
    pose=hull@rot
    span=square29(pose[...,:2])
    focus=focal if not torch.is_tensor(focal) else focal[...,None]
    goal=bbox[...,:2];radius=bbox[...,2:].clip(.022,1.85)
    depth=(focus*span[...,2:]/radius).clip(.57,33.)
    point=goal/focus
    size=focus if not torch.is_tensor(focus)else focus[...,None,:]
    for j in range(cycles):
        z=depth[...,None,:]
        uv=size*(pose[...,:2]+point[...,None,:]*z)/(pose[...,2:]+z).clip(min=.04)
        box=square29(uv)
        point=point+((goal-box[...,:2])/focus).clip(-.31,.31)*.87
        depth=(depth*(.18+.82*(box[...,2:]/radius).clip(.6,1.7))).clip(.57,33.)
    return torch.cat([point*depth,depth],-1)
def normalized29(xyz,tri,face_id=None,colors=None):
    # The public shape may lack ownership, texture or both. Never consult an image pose here.
    x=np.ascontiguousarray(xyz,dtype='d');t=np.ascontiguousarray(tri,dtype='i')
    assert np.isfinite(x).all()and x.ndim==2 and x.shape[1]==3 and 0<=t.min()<=t.max()<len(x)
    center=.5*(x.min(0)+x.max(0));diag=float(np.linalg.norm(np.ptp(x,axis=0)))
    assert diag>0 and t.shape[1]==3
    x=((x-center)/diag).astype('f')
    normal=norms28(x,t)
    ids=None if face_id is None else np.ascontiguousarray(face_id,dtype='i')
    if ids is not None:assert ids.shape==(len(t),)and ids.min()>=0
    if colors is not None:
        colors=np.ascontiguousarray(colors,dtype='f')
        assert colors.shape==(len(t),3)and np.isfinite(colors).all()and 0<=colors.min()<=colors.max()<=255.
    return NS(x=x,t=t,origin=center,diameter=diag,owner=ids,color=colors,norm=normal)
def from_cad29(m,raw25=False,paint=True):
    # Old 25 synthesized views map increasing Z toward the viewer, creating a reflection.
    # Apply that conversion only when replaying 25 renders. Real photographs and physical render pairs do not use it.
    x=m.xyz*np.float32([-1,1,1])if raw25 else m.xyz
    return normalized29(x,m.tri,m.owner,m.rgb[m.owner]if paint else None)
def world29(n):
    x,t,c=scan(n)
    return normalized29(x,t)
def packedge29(x,t):
    # Generous directional support set for perspective boundary initialization. Exact mesh used for final projection.
    from scipy.spatial import ConvexHull
    hull=ConvexHull(x)
    u=x[hull.vertices]
    if len(u)<440:return u
    v=np.float32(sphere29(584))
    idx=np.unique((u@v.T).argmax(0))
    return u[idx]
def samples29(g,n=32000):
    rng=np.random.default_rng(SEED29+41)
    tri=g.t;pts=g.x
    f=pts[tri]
    area=np.linalg.norm(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]),axis=1).astype('d')
    assert 1.e-5<area.sum()<500.
    # Surface-area sampling is uniform over triangles, not over mesh vertex density.
    seq=np.cumsum(area)/area.sum()
    v=(rng.random(n)+np.arange(n))/n
    i=np.searchsorted(seq,v).clip(0,len(tri)-1)
    rng.shuffle(i)
    # Uniform points within chosen triangles.
    s=rng.random((n,2));r=np.sqrt(s[:,0]);w=np.column_stack([1.-r,r*(1.-s[:,1]),r*s[:,1]])
    x=np.einsum('ni,nij->nj',w,f[i]).astype('f')
    data=NS(x=f29(x),normal=f29(g.norm[i]),hull=f29(packedge29(g.x,g.t)),tri=i,
            color=None if g.color is None else f29(g.color[i])/255.,n=len(x))
    return data
def zbuffer29(obj,R,t,box,size=36,limit=13000,focal=FOCAL29,paint=False):
    """Output object occupancy, normal pointing out to the camera, relative depth and optional reference RGB."""
    multiplicity=min(limit,obj.n)
    n=multiplicity
    assert n<=50000 and size*size<2**20 and R.ndim==3
    batch=len(R);u,d=project29(obj.x[:n],R,t,focal)
    v=(u-box[:,None,:2])/box[:,None,2:3]
    pix=((v+1)*(.5*size)).floor().int()
    ok=(pix.amin(2)>=0)&(pix.amax(2)<size)&(d>.04)
    where=torch.where(ok,pix[:,:,0]+size*pix[:,:,1],size*size).long()
    # Encode depth and sample index jointly so equal-depth ties always select the same sample.
    bins=((d-t[:,None,2]+1.)*20000.).clip(0,40000.).int()
    codes=bins*n+torch.arange(n,device=R.device,dtype=torch.int)
    dest=torch.full((batch,size*size+1),2147483647,dtype=torch.int,device=R.device)
    dest.scatter_reduce_(1,where,codes,reduce='amin')
    dest=dest[:,:-1]
    seen=dest<2147483647;idx=(dest%n).long()
    a=obj.normal[idx]@R
    # Make a positive viewing hemisphere without trusting winding information in imported parts.
    b=torch.where(a[:,:,2:]>0.,-a,a)
    normal=torch.cat([b[:,:,:2],-b[:,:,2:]],2)
    depth=(d-t[:,None,2]).gather(1,idx)
    parts=[seen[:,:,None].float(),normal,depth[:,:,None]]
    if paint:
        assert obj.color is not None
        parts.append(obj.color[idx])
    z=torch.cat(parts,2)*seen[:,:,None]
    q=z.view(batch,size,size,-1).permute(0,3,1,2)
    # 3x3 local support closes sparse sample holes. Never fill an unsupported disconnected area.
    avg=F.avg_pool2d(q,3,1,1)
    fill=(q[:,:1]<.5)&(avg[:,:1]>.46)
    return torch.where(fill,avg/avg[:,:1].clamp_min(.02),q)
def raster29(g,R,t,size=384,focal=FOCAL29,skip=()):
    assert size<=1024 and np.shape(R)==(3,3)and np.shape(t)==(3,)
    x=g.x@R+np.asarray(t);z=x[:,2]
    keep=z[g.t].min(1)>.015
    if len(skip):
        assert g.owner is not None
        keep&=~np.isin(g.owner,np.asarray(skip))
    u=(1.+focal*x[:,:2]/z[:,None].clip(.015))*(.5*size)
    tags=np.where(keep)[0]+1
    assert len(tags)<500000 and len(g.t)<16777215
    col=np.column_stack((tags%256,tags//256%256,tags//65536)).astype('u1')
    tri=g.t[keep]
    if not len(tri):return np.full([size,size],-1,'i')
    # Hardware helper favors larger Z. Inverse distance interpolates linearly in screen space.
    canvas=worker23().render(size,u[tri],1./z[tri],col,0)
    return canvas.astype('i')@np.int32([1,256,65536])-1
def exact29(g,R,t,size=384,focal=FOCAL29,skip=()):
    face=raster29(g,R,t,size,focal,skip)
    pick=face>=0
    n=g.norm@R
    n[n[:,2]>0]*=-1.;n[:,2]*=-1.
    masks=None if g.owner is None else np.where(pick,g.owner[face],0)
    rgb=None if g.color is None else np.where(pick[:,:,None],g.color[face],0)
    return NS(face=face,mask=pick,ids=masks,normal=np.where(pick[:,:,None],n[face],0.),rgb=rgb)
def test_geometry29():
    a=np.random.default_rng(793).normal(0.,.35,(7,2))
    q=f29(a)
    R=tilt29(q)
    assert torch.allclose(R[:,2,:2]/R[:,2,2:]*FOCAL29,q,atol=1e-6)
    assert torch.allclose(torch.linalg.det(R),torch.ones(7,device='cuda'),atol=1e-5)
    g=world29('0023');m=samples29(g)
    rot=rotations29()[::99][:7]@R
    bbox=torch.cat([q,torch.ones(7,1,device='cuda')*.26],-1)
    t=translation29(m.hull,rot,bbox,cycles=7)
    b=square29(project29(m.hull,rot,t)[0])
    assert torch.abs(b-bbox).max()<.001
    view=f29([[0.,0.,1.]]).expand(7,3)
    z=zbuffer29(m,rot,t,view,size=288,limit=32000)
    check=[]
    for i in range(7):
        frame=exact29(g,rot[i].cpu().numpy(),t[i].cpu().numpy(),288)
        hit=z[i,0].cpu().numpy()>.5
        score=(hit&frame.mask).sum()/(hit|frame.mask).sum()
        check.append(float(score))
    print('geometry check',len(g.t),np.round(check,4),'shift',float((b-bbox).abs().max()))
    assert np.median(check)>.90
if __name__=='__main__':test_geometry29()
