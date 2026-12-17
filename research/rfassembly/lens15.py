"""Convert a centered virtual view into a true perspective camera. Works on predictions and the supplied mesh alone."""
from freepose15 import *
from scipy.spatial.transform import Rotation as RR15
LENS15=S15/'intrinsic-prior.json'
RES15=96
FLIP15=np.float64([1,-1,-1])
def prior15():
    # No intrinsic or pose of the query enters the inference graph.
    assert not LOCK15.exists()
    ids=verified15()['development']['train']
    kk=np.stack([pose_for_grading(n,s)[1]for n in ids for s in frame_names(n)])
    assert len(kk)==594
    frozen_file(LENS15,dict(train=ids,count=len(kk),resolution=384,k=np.median(kk,axis=0).tolist(),
          desc='Median RGB intrinsics over the predesignated training photographs, after center crop.'))
def K15():
    return np.asarray(read09(LENS15)['k'],dtype='d')
def footprint15(mesh):
    t=mesh[0]
    form,_=sample_surface(.4*t,np.full((len(t),3),.55,'f'),np.ones(len(t),'i'),'unpainted15')
    return np.float64(form[0].cpu().numpy())/.4
def virtual15(x,p):
    rot=matrix15(np.float64(p[:3]))
    v=x@rot
    uv=v[:,:2]*[1,-1]/(2.5-v[:,2:3])
    lo,hi=uv.min(0),uv.max(0)
    return rot,((uv-(lo+hi)*.5)*(2.*p[5]/(hi-lo).max())+p[3:5]+1.)*192.
def convert15(x,p,k,rule='ray'):
    rot,uv=virtual15(x,p)
    f=k.diagonal()[:2];center=k[:2,2]
    rays=(uv-center)/f
    if rule!='zero':
        aim=(192*(p[3:5]+1.)-center)/f
        if rule=='mean':aim=rays.mean(0)
        t=np.linalg.norm(aim)
        s=np.arctan(t)/max(1.e-8,t)
        c=RR15.from_rotvec(np.array([-aim[1],-aim[0],0.])*s).as_matrix()
        rot=rot@c.T
    mat=rot*FLIP15
    # For each surface point, r*(Z + tz) = xy + txy. Eliminate txy before solving for tz.
    val=x@mat
    rhs=rays*val[:,2:]-val[:,:2]
    dr=rays-rays.mean(0)
    z=-np.sum(dr*rhs)/max(1.e-10,np.sum(dr*dr))
    z=np.clip(z,.59,80.)
    t=np.r_[rhs.mean(0)+z*rays.mean(0),z]
    return mat,t
def project15(x,r,t,k):
    q=x@r+t
    return q[:,:2]*k.diagonal()[:2]/q[:,2:3].clip(.04)+k[:2,2],q
def draw15(uv,n=RES15):
    # Same sampling and pinhole filling convention as pose09.colorize.
    xy=np.floor(uv*(n/384.)).astype('i')
    ok=(xy[:,0]>=0)&(xy[:,0]<n)&(xy[:,1]>=0)&(xy[:,1]<n)
    z=xy[ok]
    mask=np.zeros((n,n),np.uint8);mask[z[:,1],z[:,0]]=1
    return mask|(cv2.boxFilter(mask,cv2.CV_16U,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)>=5).astype('u1')
def sdf15(mask):
    d=cv2.distanceTransform(mask,cv2.DIST_L2,5)-cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
    d=(d-.5*np.sign(d)).clip(-18,18).astype('f')
    sd=cv2.GaussianBlur(d,(3,3),.54)
    return np.dstack([sd,cv2.Sobel(sd,-1,1,0,scale=1/8),cv2.Sobel(sd,-1,0,1,scale=1/8)])
def retreat15(x,k,init,photo,rounds=7):
    """Robust point-to-contour optimization. No shape labels or nearest camera oracle."""
    n=photo.shape[0];assert photo.shape==(n,n)
    fg=np.float32(photo).clip(0,1)
    mm=(fg>.5).astype('u1')
    if min(mm.sum(),(1-mm).sum())<14:return init
    sdf=sdf15(mm)
    r,t=init;best=init;top=-float('inf')
    zoom=n/384.
    f=zoom*k.diagonal()[:2]
    kernel=np.ones((3,3),'u1')
    for step in range(rounds+1):
        uv,local=project15(x,r,t,k)
        rendered=draw15(uv,n)
        area=rendered.sum()
        if area<12:break
        # Choose the iterate using predicted foreground evidence only.
        quality=float(2.*(rendered*fg).sum()/(area+fg.sum()+1.e-9))
        if quality>top:top=quality;best=r,t
        if step==rounds:break
        edge=cv2.erode(rendered,kernel,borderType=cv2.BORDER_REPLICATE)!=rendered
        y,xp=np.nonzero(edge)
        if len(y)<10:break
        a=cv2.Sobel(rendered,cv2.CV_32F,1,0)[y,xp];b=cv2.Sobel(rendered,cv2.CV_32F,0,1)[y,xp]
        h=.47/np.hypot(a,b).clip(1.)
        tx=xp-a*h;ty=y-b*h
        v=cv2.remap(sdf,np.float32(tx[:,None]),np.float32(ty[:,None]),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[:,0]
        # Local depth from front-most points for the edge vertices.
        idx=np.floor(uv*zoom).astype('i').clip(0,n-1)
        binid=idx[:,1]*n+idx[:,0]
        depth=np.full(n*n,1.e6,dtype='d')
        np.minimum.at(depth,binid,local[:,2])
        z=depth.reshape(n,n)[y,xp]
        ok=(z<1.e5)&(np.hypot(v[:,1],v[:,2])>.26)&(xp>0)&(y>0)&(xp<n-1)&(y<n-1)
        if ok.sum()<10:break
        z=z[ok];err=v[ok,0].astype('d')
        norm=(np.column_stack([tx[ok]+.5,ty[ok]+.5])-zoom*k[:2,2])/f
        pos=np.column_stack([norm*z[:,None],z])-t
        du=v[ok,1:]*f/z[:,None]
        grad=np.column_stack([du,-(du*norm).sum(1)])
        jac=np.column_stack([np.cross(pos,grad),du*t[2]/f,grad@t])
        weights=(1+(err/2.35)**2)**-.75
        eq=jac.T*weights
        cov=eq@jac
        damp=np.diag((np.diag(cov)+np.float64([28.,28.,28.,3.,3.,52.]))*.098)
        delta=np.linalg.solve(cov+damp,-eq@err)
        delta*=.82/max(1.,np.linalg.norm(delta[:3])/.072,np.linalg.norm(delta[3:5])/1.65,abs(delta[-1])/.065)
        if np.linalg.norm(delta[:3])<.0004 and np.linalg.norm(delta[3:])<.01:break
        r=r@RR15.from_rotvec(delta[:3]).as_matrix().T
        t=t*np.exp(delta[-1]);t[:2]+=delta[3:5]*t[2]/f
        if t[2]<.55:break
    return best
def fit_lens15(x,k,p,fg,method):
    base,refit=method.split('_')
    assert base in ['zero','ray','mean']and refit in ['init','fit']
    r,t=convert15(x,p,k,base)
    if refit=='fit':r,t=retreat15(x,k,(r,t),fg)
    uv,_=project15(x,r,t,k)
    return r,t,draw15(uv)
def solve15(x,k,poses,fg,method):
    out=[fit_lens15(x,k,p,o,method)for p,o in zip(poses,fg,strict=True)]
    ret={s:np.stack(v)for s,v in zip(['rot','t','map'],zip(*out))}
    assert np.isfinite(ret['t']).all() and (ret['t'][:,2]>.5).all()
    assert np.allclose(np.linalg.det(ret['rot']),1.,atol=1.e-6)
    return ret
if __name__=='__main__':prior15()
