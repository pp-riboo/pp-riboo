"""RGB, owner and depth rendering for local 31146 geometry diagnostics. No reference pixels are copied."""
from layout23 import *
import importlib.util,contextlib,io
@lru_cache(1)
def worker23():
    py=BODY19.parent/'depth.py';cs=BODY19.parent/'DepthRaster.cs'
    assert sha09(py)=='ba1a559daac0835bc7e32ad9306f64972f85122c08bf1616d2ddfc2428e03353'
    assert sha09(cs)=='b0dd59b875d5beaf624d2988d7d19f971ccc05cea0e55c616fc64b7da60e7c3d'
    spec=importlib.util.spec_from_file_location('project_depth23',py);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert sha09(mod.WORKER)=='dca63fe8b27d6568ed6b675e2cc367a4f4e680358f96745708b0c946256dfbb9'
    with contextlib.redirect_stdout(io.StringIO()):mod.check()
    return mod
def basis23(a=36,e=32,r=0):
    a,b,c=np.deg2rad([a,e,r])
    x=np.float32([np.cos(a),0,np.sin(a)])
    y=np.float32([-np.sin(b)*np.sin(a),np.cos(b),np.sin(b)*np.cos(a)])
    return np.stack([np.cos(c)*x+np.sin(c)*y,-np.sin(c)*x+np.cos(c)*y,np.cross(x,y)])
def cook23(rows):
    p=[];tri=[];palette=[[0]*3];idx=[];off=0
    for i,r in enumerate(rows,1):
        v,t=raw23(r['design'])
        pos=v@np.float32(r['rot']).reshape(3,3).T+np.float32(r['center'])
        p.append(pos);tri.append(t+off);off+=len(pos)
        idx.append(np.full(len(t),i,dtype='i'))
        color=r['color']
        c=library()[2][str(color)]
        if color==47:c=[214,226,236]
        palette.append(c)
    return SimpleNamespace(xyz=np.vstack(p),tri=np.vstack(tri),owner=np.concatenate(idx),rgb=np.float32(palette))
def project23(mesh,basis,width=800,fraction=.9,dist=0.):
    view=mesh.xyz@basis.T
    mid=(view.max(0)+view.min(0))*.5
    view-=mid
    xy=view[:,:2]if not dist else view[:,:2]*dist/(dist-view[:,2:3])
    scale=width*fraction/np.max(np.ptp(xy,0))
    offset=np.full(2,width*.5,'f')-scale*(xy.max(0)+xy.min(0))*.5
    return SimpleNamespace(p=xy*scale+offset,z=view[:,2],scale=scale,center=mid,offset=offset,basis=basis,size=width)
def shade23(m,proj,mark=None,light=(-.38,-.60,.74)):
    pos=np.column_stack([proj.p/proj.scale,proj.z])
    v=pos[m.tri]
    n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    n/=np.linalg.norm(n,axis=-1,keepdims=True).clip(1.e-7)
    n[n[:,2]<0]*=-1.
    u=np.float32(light);u/=np.linalg.norm(u)
    b=u+[0.,0.,1.];b/=np.linalg.norm(b)
    ambient=np.clip(.49+.18*n[:,2]-.1*n[:,1]+np.maximum(0,n@u)*.50,.36,1.15)
    glint=31.*np.maximum(0,n@b)**58+9.*np.maximum(0,n@b)**9
    pal=m.rgb.copy()
    if mark:
        pal=.55*pal+.18*pal.mean(1,keepdims=True)+28.
        pal[list(mark)]=[251,109,30]
    return np.clip(ambient[:,None]*pal[m.owner]+glint[:,None]+3.,0,252).astype('u1')
def frame23(m,proj,ink,remove=()):
    mask=~np.isin(m.owner,list(remove))if len(remove)else slice(None)
    face=m.tri[mask]
    return worker23().render(proj.size,proj.p[face],proj.z[face],ink[mask],0)
def layers23(m,proj,remove=()):
    z=proj.z[m.tri].mean(1)
    iz=np.rint(1+(z-z.min())/max(.0001,z.max()-z.min())*253.)
    pack=np.column_stack((m.owner%256,m.owner//256,iz)).astype('u1')
    pix=frame23(m,proj,pack,remove)
    return pix[:,:,0].astype('i')+256*pix[:,:,1].astype('i'),pix[:,:,2]
def preview23(rows,a=36,e=32,s=768,mark=None,r=0,cut=True):
    c=cook23(rows)
    proj=project23(c,basis23(a,e,r),s)
    ink=shade23(c,proj,mark)
    raw=frame23(c,proj,ink).astype('f')
    owner,depth=layers23(c,proj)
    edge=(owner!=cv2.erode(owner.astype('f'),np.ones((3,3),'u1')))|(depth.astype('f')>cv2.erode(depth,np.ones((3,3),'u1')).astype('f')+10)
    raw[edge]*=.63
    raw[owner==0]=[224,236,241]
    u=raw[:,:,::-1].copy().astype('u1')
    if cut:
        x,y,w,h=cv2.boundingRect((owner>0).astype('u1'))
        u=u[max(y-8,0):min(s,y+h+8)]
    return u
