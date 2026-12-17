import numpy as np,math
R=math.sqrt(2.);d=2-R;pi=math.pi
K=64
def v(x,y,z=0):return np.float64([x,y,z])
def positive(x):return np.maximum(0,x)
def xyz(points):return np.array([v(*p)if len(p)==2 else np.array(p)for p in points])
def rotate(points,start,end,angle):
    p=xyz(points)-start
    u=(end-start)/np.linalg.norm(end-start)
    c=math.cos(angle);s=math.sin(angle)
    return start+p*c+np.cross(u,p)*s+np.outer(p@u,u)*(1-c)
def face(points):
    p=xyz(points)
    return p if np.cross(p[1]-p[0],p[2]-p[0])[2]>=0 else p[::-1].copy()
def sq(diamond=False):
    return [face([(0,R),(-R,0),(0,-R),(R,0)]) if diamond else face([(-1,-1),(1,-1),(1,1),(-1,1)])]
def motion(function):
    frames=[function(i/K)for i in range(K+1)]
    n=len(frames[0]);assert all(len(x)==n for x in frames)
    return [np.stack([f[i]for f in frames])for i in range(n)]
def split(p,n,h):
    parts=[]
    for side in [-1,1]:
        ring=[]
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            m=(np.dot(n,a)-h)*side;k=(np.dot(n,b)-h)*side
            if m>=-1.e-8:ring.append(a.copy())
            if m*k<0 and min(abs(m),abs(k))>1.e-8:ring.append(a+(b-a)*m/(m-k))
        parts.append(np.array(ring)if len(ring)>2 else None)
    return parts
def hinge(base,normal,h,reset=False,mountain=False):
    normal=np.float64(normal)
    h/=np.linalg.norm(normal);normal=normal/np.linalg.norm(normal)
    n=v(*normal);center=h*n;end=center+v(-n[1],n[0])
    low=[];high=[]
    for p in base:
        u,w=split(p,n,h)
        if u is not None:low.append(u)
        if w is not None:high.append(w)
    assert low and high
    def calc(t):
        angle=pi*((1-abs(1-2*t))if reset else t)*(-1 if mountain else 1)
        return low+[rotate(p,center,end,angle)for p in high[::-1]]
    seq=motion(calc)
    return (base if reset else [x[-1].round(12)for x in seq]),seq
def ear(alpha,mirror):
    # A four-crease rabbit ear. The shorter rotation is the root where
    # the outer corner remains above the tucked triangle.
    Q=v(-d,0);top=v(0,R);bottom=v(0,-R);m=v(-1,R-1);left=v(-R,0)
    B=bottom-Q;B/=np.linalg.norm(B);T=top-Q;T/=np.linalg.norm(T)
    p=left-Q;z=m-Q
    L=rotate([left],Q,bottom,alpha)[0]-Q
    center=(z@T)*T;t=z-center;u=np.cross(T,z)
    a=L@t;b=L@u;c=p@z-L@center
    delta=max(0,b*b+(a+c)*(a-c))
    if alpha<1.e-7:beta=0.
    elif alpha>pi-1.e-7:beta=pi
    else:
        roots=[(b+sign*math.sqrt(delta))/(a+c)for sign in [-1,1]]
        beta=-2*math.atan(min(roots,key=abs))
    M=rotate([m],Q,top,-beta)[0]
    if alpha>0 and abs(np.linalg.norm(M-Q-L)-np.linalg.norm(m-left))>1e-5:
        M=rotate([m],Q,top,beta)[0]
    panels=[[bottom,top,Q],[Q,top,M],[Q,M,L+Q],[Q,L+Q,bottom]]
    return [np.array(p)if mirror<0 else np.array(p[::-1])*v(-1,1,1)for p in panels]
