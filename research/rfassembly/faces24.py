"""Side, top and slice diagnostics for sparse multi-view labeling. Never used for classification."""
from grid24 import *
def near24(g):
    a=g.xyz[g.t]
    p=a.mean(1)
    v=g.x[g.t]
    f=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
    area=np.linalg.norm(f,axis=1)
    n=f/area[:,None].clip(1e-9)
    n=n@g.basis
    hsv=g.c[g.t].mean(1)*255
    return p,n,area,hsv
def plate24(n,axis=1,width=38,mins=None,limit=None):
    """Top looking down onto successive horizontal slices. Thin parts only count if an exposed surface was scanned."""
    g=grid24(n)
    u=g.xyz
    idx=[i for i in range(3)if i!=axis]
    if axis==0:idx=[idx[1],idx[0]]
    direction=1 if axis==1 else -1
    arr=g.xyz[:,idx]
    start=np.floor(arr.min(0)+.39)
    stops=np.ceil(arr.max(0)-.45)
    size=(stops-start)*PITCH24[idx]/8.
    sz=(size*width+32).round().astype('i')
    assert max(sz)<=1024
    pix=((arr-start)*width*PITCH24[idx]/8.)+22
    if axis!=1:pix[:,1]=sz[1]+12-pix[:,1]
    color=g.c[g.t].mean(1)[:,::-1]*255
    h=g.xyz[g.t,axis].mean(1)
    out=[]
    for k in range(int(np.floor(u[:,axis].min()+.5)) if mins is None else mins,int(np.ceil(u[:,axis].max()-.5)) if limit is None else limit):
        pad=.5 if axis==1 else .23
        keep=(h>=k-pad+.03)&(h<=k+1.+pad-.03)
        if not keep.any():continue
        v=worker23().render(max(sz),pix[g.t[keep]],g.xyz[g.t[keep],axis]*direction,color[keep],222)[:sz[1],:sz[0]].copy()
        cv2.putText(v,str(k),(0,14),0,.46,(20,20,95),1,cv2.LINE_AA)
        xx=np.arange(start[0],stops[0]+1);yy=np.arange(start[1],stops[1]+1)
        scratch=v.copy()
        for a,x in enumerate(xx):
            r=int(round(22+a*width*PITCH24[idx[0]]/8))
            cv2.line(scratch,(r,21),(r,sz[1]),(0,0,0),1)
            cv2.putText(v,str(int(x)),(r-3,15),0,.35,(31,31,31),1)
        for a,y in enumerate(yy):
            r=int(round(22+a*width*PITCH24[idx[1]]/8))
            if axis!=1:r=sz[1]+12-r
            cv2.line(scratch,(20,r),(sz[0],r),(0,0,0),1)
            if axis==1 or y%3==1:cv2.putText(v,str(int(y)),(0,r+4),0,.35,(31,31,31),1)
        v=cv2.addWeighted(v,.86,scratch,.14,0)
        out.append(v)
    return out
def slices24(n,axis=2,width=32,side=3,mins=None,limit=None):
    v=plate24(n,axis,width,mins,limit)
    return stack24([v[i:i+side]for i in range(0,len(v),side)])
def points24(n,order=(1,-2,3),px=35):
    g=grid24(n)
    b=ortho24(n,order,px)
    axis=np.abs(order)-1
    p=g.xyz[:,axis]*np.sign(order);scale=px*PITCH24[axis]/8.
    lo=np.floor(p.min(0)+.25).astype('i');hi=np.ceil(p.max(0)-.25).astype('i')
    xy=(p[:,:2]-lo[:2])*scale[:2]+28
    z=p[:,2];i=axis[2]
    for j in range(lo[1],hi[1]):
        if axis[1]==1 and j%3!=1:continue
        for k in range(lo[0],hi[0]):
            selected=(abs(p[:,0]-k-.5)<.34)&(abs(p[:,1]-j-.5)<(.75 if axis[1]==1 else .34))
            if not selected.any():continue
            value=np.percentile(z[selected],81)*np.sign(order[2])
            s=str(int(round(value)))
            x,y=np.rint((np.array([k,j])+.5-lo[:2])*scale[:2]+28).astype('i')
            fill=(10,10,10)if b[y,x].mean()>140 else(238,238,238)
            cv2.putText(b,s,(x-5*len(s),y+6),0,.48,fill,1,cv2.LINE_AA)
    return b
def depth24(n,w=36):
    return stack24([[points24(n,order,w)for order in row]for row in [[(1,-2,3),(3,-2,1),(1,-2,-3)],[(1,3,2),(3,-2,-1)]]])
