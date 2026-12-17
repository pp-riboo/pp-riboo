"""Annotator for real multi-view assemblies. Recover local stud lattices from the released surface geometry."""
from source10 import *
from look23 import worker23
from types import SimpleNamespace as NS
from collections import defaultdict
from scipy.optimize import least_squares
import io, math
S24=P/'v24'
PITCH24=np.float64([8.,3.2,8.])
def singles24(split):return [n for n in groups(split)if '_'not in n]
def rotation24(x,t):
    u=x[t[:,1]]-x[t[:,0]];v=x[t[:,2]]-x[t[:,0]]
    f=np.cross(u,v)
    area=np.linalg.norm(f,axis=1)
    f=f/area[:,None].clip(1e-9)
    ok=np.abs(f[:,1])<.25
    th=np.angle(np.dot(area[ok],np.exp(4j*np.arctan2(f[ok,2],f[ok,0]))))/4.
    co=np.cos(th);s=np.sin(th)
    r=np.array([[co,0,-s],[0,1.,0],[s,0,co]])
    for size in [.28,.22,.19,.15,.13,.115,.1,.1]:
        f0=f@r
        k=np.argmax(abs(f0),1)
        selected=f0[np.arange(len(k)),k]
        w=area*np.exp(-(1-selected**2)/(2*size**2))
        m=f.T@(np.eye(3)[k]*np.sign(selected*w)[:,None]*w[:,None])
        l,d,h=np.linalg.svd(m)
        r=l@h
        assert np.linalg.det(r)>.9999
    return r,f@r,area
def circ24(x,w,pitch):
    v=np.sum(np.exp(2j*np.pi*x/pitch)*w)/w.sum()
    return np.angle(v)*pitch/(2*np.pi),abs(v)
@lru_cache(22)
def grid24(n):
    x,t,c=scan(n);r,d,area=rotation24(x,t)
    mid=x.mean(0);p=(x-mid)@r;tri=p[t].mean(1)
    phase=[];quality=[];weights=[]
    for j in range(3):
        w=area*np.exp(-(1.-d[:,j]**2)/(2*.168**2))
        weights.append(w)
        a,q=circ24(tri[:,j],w,PITCH24[j])
        phase.append(a);quality.append(q)
    scale=PITCH24.copy()
    for it in range(4):
        u=(tri-phase)/scale
        cent=(p-phase)/scale
        idx=np.rint(u)
        field=(tri-phase)-idx*scale
        y=(field/[.5,.36,.5])
        w=np.stack(weights,1)*np.exp(-.5*y*y)
        # Fit scale and orientation with a prior towards standard stud pitch; uncovered stud tops are outliers.
        m=len(w)
        jac=np.zeros((m,3,7))
        for a in range(3):
            j=(a+1)%3;k=(a+2)%3
            jac[:,a,j]=-tri[:,k];jac[:,a,k]=tri[:,j]
            jac[:,a,3+a]=-1.
            jac[:,a,6]=-idx[:,a]*PITCH24[a]
        jj=jac.reshape(-1,7);ww=w.ravel()
        prior=np.diag([1.e6]*3+[.001]*3+[2.e6])
        delta=np.linalg.solve(jj.T@(jj*ww[:,None])+prior,-(field*w).reshape(-1)@jj)
        r=r@cv2.Rodrigues(delta[:3])[0]
        p=(x-mid)@r;tri=p[t].mean(1)
        phase+=delta[3:6];scale+=delta[6]*PITCH24
    # coordinate of first main external wall, including clipped open bottoms
    relative=(p-phase)/scale
    mins=np.round(np.quantile(relative,.002,axis=0)).astype('i')
    offset=(phase+mins*scale)@r.T+mid
    pts=(x-offset)@r/scale
    return NS(uid=n,xyz=pts,x=x,t=t,c=c,scale=scale,basis=r,origin=offset,confidence=np.array(quality))
def ortho24(n,order=(1,-2,3),px=29,grid=True,depth=False,show_temp=False):
    g=grid24(n)
    axis=np.abs(order)-1
    p=g.xyz[:,axis]*np.sign(order)
    scale=px*PITCH24[axis]/8.
    lo=np.floor(p.min(0)+.25).astype('i');hi=np.ceil(p.max(0)-.25).astype('i')
    offset=28.-lo[:2]*scale[:2]
    wh=np.minimum(1024,np.rint(55.+(hi-lo)[:2]*scale[:2]).astype('i'))
    wh=np.maximum(64,wh)
    xy=p[:,:2]*scale[:2]+offset; z=p[:,2]
    rgb=np.rint(g.c[g.t].mean(1)*255.).astype('u1')
    if depth:
        k=np.rint((z[g.t].mean(1)-lo[2])*PITCH24[axis[2]]).clip(0,220)
        rgb=cv2.applyColorMap(np.uint8(k*(240/k.max())),cv2.COLORMAP_TURBO)[:,0]
    rgb=rgb[:,::-1]
    out=worker23().render(max(wh),xy[g.t],z[g.t],rgb,234)[:wh[1],:wh[0]].copy()
    if grid:
        vis=out.copy()
        for j in range(2):
            for i in range(lo[j],hi[j]+1):
                v=int(round(offset[j]+scale[j]*i));k=int(i*np.sign(order[j]))
                if j==0:left=(v,18);right=(v,wh[1]-14);at=(v-7,15)
                else:left=(20,v);right=(wh[0]-8,v);at=(0,v+4)
                strong=axis[j]!=1 or k%3==0
                cv2.line(vis,left,right,(70,20,20) if strong else(98,92,102),1,cv2.LINE_AA)
                if strong or scale[j]>17:cv2.putText(out,str(k),at,0,.39,(108,28,39),1,cv2.LINE_AA)
        out=cv2.addWeighted(out,.75,vis,.25,0)
    return out
def stack24(rows):
    out=[]
    for row in rows:
        h=max(x.shape[0]for x in row)
        out.append(np.hstack([cv2.copyMakeBorder(a,0,h-a.shape[0],0,0,0,value=(244,244,244))for a in row]))
    w=max(x.shape[1]for x in out)
    return np.vstack([cv2.copyMakeBorder(a,0,0,0,w-a.shape[1],0,value=(244,244,244))for a in out])
def show24(n,px=28,grid=True):
    return stack24([[ortho24(n,order,px,grid)for order in row]for row in [
           [(1,-2,3),(3,-2,1),(1,-2,-3)],[(1,3,2),(3,-2,-1),(1,3,-2)]]])
if __name__=='__main__':
    for n in singles24('train')+singles24('dev'):
        m=grid24(n)
        print(n,m.confidence.round(2),round(m.scale[0],3),np.min(m.xyz,0).round(1),np.max(m.xyz,0).round(1))
