"""Check tentative instance labels with the point support of the released surface and rotating LDraw prototypes.
A robust gate provides a separate mask-only tier. No extrapolation to the unannotated portions of the photo.
"""
from develop24 import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from faces24 import near24
def roi24(q,xyz):
    lo=np.float64(q['lo']);hi=np.float64(q['hi'])
    return np.where(((xyz>=lo-[.15,.35,.15])&(xyz<=hi+[.15,.81,.15])).all(1))[0]
@lru_cache(220)
def canonical24(stem):
    v,t=local(stem+'.dat')
    xx=np.float64(v)*np.array([.4,-.4,-.4])
    tri=xx[t];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0]
    area=np.linalg.norm(np.cross(a,b),axis=1)*.5
    rng=np.random.default_rng(115631)
    count=min(120000,max(12000,int(area.sum()*8)))
    ix=rng.choice(len(area),count,p=area/area.sum())
    uv=rng.random((2,count))
    uv[:,uv.sum(0)>1]=1.-uv[:,uv.sum(0)>1]
    pts=tri[ix,0]+a[ix]*uv[0,:,None]+b[ix]*uv[1,:,None]
    lo=xx.min(0);hi=xx.max(0)
    pts=np.concatenate([pts,xx])
    mid=.5*(lo+hi);mid[1]=lo[1]
    return cKDTree(pts-mid),hi-lo,mid
def adjust24(q,p):
    lo=np.float64(q['lo']);hi=np.float64(q['hi'])
    cent=(hi+lo)*.5;cent[1]=lo[1]
    xyz=(p-cent)*PITCH24
    slot=(hi-lo)*PITCH24
    dists=np.maximum(0,abs(xyz[:,[0,2]])-slot[[0,2]]*.5)
    over=xyz[:,1]-slot[1];below=-xyz[:,1]
    modulo=(p[:,[0,2]]%1-.5)*8.
    stud=np.sqrt(np.sum(modulo**2,1))<2.56
    diff=np.maximum(0,np.maximum(over-stud*1.62,below))
    border=np.sqrt(np.sum(dists*dists,1)+diff**2)
    if not q['design']:
        return border+.45,0,0.
    tree,measure,mid=canonical24(q['design'])
    vals=[]
    for i in range(4):
        a=np.rint(Rotation.from_rotvec([0,i*np.pi*.5,0]).as_matrix())
        if np.max(np.abs((abs(a)@measure-slot)[[0,2]]))>.39:continue
        dist=tree.query(xyz@a,k=1)[0]
        central=(border<.32)
        if not central.any():continue
        loss=np.mean(np.minimum(dist[central],2.)**1.3)
        vals.append((loss,i,dist))
    if not vals:return 4.+border,0,9.
    loss,j,d=min(vals,key=lambda z:(z[0],z[1]))
    return np.sqrt(d*d+(border*1.2)**2),j*90,float(loss)
def fit24(n,rows):
    g=grid24(n);p,vec,area,c=near24(g)
    a=np.full(len(p),2.4);own=np.zeros(len(p),'i')
    initial=[]
    for q in rows:
        ix=roi24(q,p)
        dist,rot,cost=adjust24(q,p[ix])
        # Prefer the known side wall at a seam. Exclude uncertain overreach at the end of a stud or column.
        cut=np.maximum(np.maximum(q['lo']-p[ix],p[ix]-q['hi']),0)
        cut[:,1]=0
        dist+=np.linalg.norm(cut[:,[0,2]],axis=1)*5.
        better=a[ix]>dist
        own[ix[better]]=q['index'];a[ix[better]]=dist[better]
        initial.append(dict(q,yaw=int(rot),rough=round(cost,4),candidates=len(ix)))
    fine=[]
    for q in initial:
        k=q['index'];mask=own==k;ix=np.where(mask)[0]
        if not len(ix):
            fine.append(dict(q,support=0,usable='unused',rgb=[0,0,0]));continue
        field=a[ix];sample=area[ix]
        vis=sample.sum()*.5
        solid=float(sample[field<.86].sum()/max(sample.sum(),.01))
        xyz=p[ix];delta=(np.ptp(xyz,axis=0)*PITCH24)
        base=(np.float64(q['hi'])-q['lo'])*PITCH24
        spread=(delta/base)
        cc=c[ix]
        # Allow highlights and cast shadows, flag distinct bright paint colors on one labelled surface.
        rgb=np.median(cc,0)
        cunit=(cc+2.)/np.linalg.norm(cc+2.,axis=1,keepdims=True)
        u=np.median(cunit,axis=0)
        norm=np.linalg.norm(cunit-u/np.linalg.norm(u),axis=1)
        color_bad=float(sample[norm>.25].sum()/max(sample.sum(),.001))
        rel=np.linalg.norm(cc,axis=1)
        lo,hi=np.quantile(rel,[.12,.88])
        variability=hi/max(5.,lo)
        ok=solid>=.66 and q['rough']<.96 and vis>=36 and color_bad<.16 and variability<2.8
        if not q['design']:ok=False
        if ok and q['confidence']=='geometry':level='geometry'
        elif vis>=25 and color_bad<.26 and variability<3.6 and(solid>=.48 or not q['design']):level='mask_only'
        else:level='unused'
        a[ix[(field>1.24)]]=2.4
        fine.append(dict(q,support=round(float(vis),2),fit=round(solid,3),coverage=spread.round(2).tolist(),chroma_outliers=round(color_bad,3),
             variation=round(float(variability),2),usable=level,rgb=np.rint(rgb).astype('i').tolist()))
    keep=np.array([False]+[q['usable']!='unused'for q in fine])
    own[(a>=2.4)|~keep[own]]=0
    return NS(rows=fine,ids=own,dist=a,g=g)
@lru_cache(22)
def base24(n):return fit24(n,annotated24(n))
def printed24(n,brief=False):
    r=base24(n)
    print(n,Counter(q['usable']for q in r.rows),round(np.mean(r.ids>0),3))
    if brief:return
    for q in r.rows:
        print(q['index'],q['design'],q['lo'],q['usable'][:3],q['yaw'],q['rough'],q.get('fit'),q.get('chroma_outliers'),q.get('variation'),q.get('coverage'),q['rgb'])
if __name__=='__main__':
    for split in ('train','dev'):
        tot=Counter()
        for n in singles24(split):
            printed24(n,True);tot.update(q['usable']for q in base24(n).rows)
        print(split,tot)
