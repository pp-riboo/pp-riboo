"""Coarse solid proxies in stud units, modeled from intact reference views only.
Not inventory, official CAD, or instruction steps. Edges indicate expected neighbors."""
from foreground06 import *
from generate import depth
from functools import lru_cache
depth.WORKER=P/'Raster.exe'
palette={'w':(217,213,204),'k':(35,32,36),'s':(87,90,91),'g':(39,139,81),
 'r':(193,46,47),'p':(217,147,179),'b':(160,110,75),'t':(210,178,156)}
def solids(cat):
    items=[]
    def part(pos,dims,ink='w',z=0,x=0,cylinder=False):
        a,b=np.deg2rad([z,x]);c,s=np.cos(a),np.sin(a);d,f=np.cos(b),np.sin(b)
        rot=np.float32([[c,-s,0],[s,c,0],[0,0,1]])@np.float32([[1,0,0],[0,d,-f],[0,f,d]])
        if cylinder:
            t=np.linspace(0,2*np.pi,12,endpoint=False)
            base=np.stack([np.sin(t),np.cos(t)],1)
        else:base=np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])
        n=len(base);tri=[]
        v=np.array([[i,j,k] for j in [-1,1] for i,k in base])*np.array(dims)/2
        for i in range(n):
            j=(i+1)%n;tri.extend([[i,j,j+n],[i,i+n,j+n]])
            if i>0 and i<n-1:tri.extend([[0,i,i+1],[n,i+n,i+n+1]])
        items.append((np.float32(v@rot.T+np.array(pos)),np.int32(tri),palette[ink]))
    if cat=='Elephant':
        part((0,1.22,1),(2,2.44,2),'s')
        part((0,3,0),(2,1.2,4))
        part((0,3.8,-1),(2,.4,2),'k')
        for i in (-1,1):
            part((i*.5,4.25,-1),(1,.5,2))
            part((i*.5,3.76,-2.21),(.94,.42,.94),'k',x=90,cylinder=True)
            part((i*1.18,4,-1),(.62,.52,.9))
            part((i*1.58,3.96,-1),(.68,.62,.7))
            part((i*2.94,3.05,-1),(3.18,.32,1),'s',z=-i*34)
        part((0,3,-2.2),(1,.55,.6))
        part((0,1.71,-3.12),(1,3.04,.32),'s',x=33)
    elif cat=='Pig':
        part((0,.83,0),(2,.8,4),'p')
        for i in (-1,1):
            for j in (-1,1):part((.5*i,.21,1.48*j),(.94,.42,.94),'k',cylinder=True)
            part((.5*i,1.59,-1),(1,.8,2),'p')
            part((i*1.15,1.49,-.81),(.46,.82,1),'p',z=i*16)
            part((.5*i,1.55,-2.23),(.92,.46,.92),'k',x=90,cylinder=True)
        part((0,1.43,1),(2,.4,2))
        part((0,2.2,-1),(1.97,.43,1.97),'k',cylinder=True)
        part((0,.72,-2.22),(2,.5,.7))
        part((0,.94,2.37),(.48,.46,.85))
    elif cat=='Bird':
        part((0,.2,0),(1,.4,2),'s')
        part((0,.59,.49),(1,.4,1),'k')
        part((0,1,0),(1,.42,2),'k')
        for i in (-1,1):
            part((i,1.4,0),(1,.42,2),'r')
        part((0,1.4,.83),(1,.4,2.5),'k')
        part((0,1.69,2.27),(1.5,.3,1.8),'g')
        part((0,1.83,1.01),(1,.45,2),'s')
        part((0,1.92,-.55),(1.1,.76,1.1),'k')
        part((0,2.53,-.56),(1,.47,1),'k',cylinder=True)
        part((0,1.87,-1.76),(.78,1.55,.78),'r',x=90,cylinder=True)
    elif cat=='Unicorn':
        for i in (-1,1):
            part((0,.24,i*2),(1,.48,1),cylinder=True)
            part((0,1.03,i*2),(1,1.2,1))
        part((0,2.14,0),(1,1.2,5))
        part((0,2.93,0),(2,.42,2))
        part((0,2.92,2.46),(1,.44,2))
        part((0,3.33,-1.55),(2,1.2,1),'s')
        part((0,3.33,-2.51),(2,1.2,1))
        part((0,4.52,-2.98),(2,1.2,4))
        part((0,4.56,-5.16),(2,.4,1.17),'k',x=90)
        part((0,5.26,-2.68),(2,.38,1))
        part((0,6.09,-2.68),(.77,1.3,.77),cylinder=True)
        for i in (-1,1):
            part((i*1.16,4.57,-2.74),(1,.38,1),'k',z=90,cylinder=True)
            part((i*.51,5.33,-1.43),(.87,.84,1.05))
        for j in range(3):part((0,3.42+j*.58,-.71),(2,.52,.69))
    elif cat=='Parrot':
        part((0,1.4,0),(1,2.4,1))
        for i in (-1,1):
            part((0,.2,i*.64),(1,.4,1.28))
            part((i*.71,1.82,0),(.6,1.75,1.92))
            part((i*2,3.06,0),(2,.4,1.74),z=-i*15)
            part((i*3.59,2.65,0),(1.48,.4,1.02),z=-i*15)
            part((i*.55,3.29,0),(1.16,.4,.8),'b')
            part((i*.49,5.45,-.03),(1,.53,3))
        part((0,4,0),(1,1.04,1),'p')
        part((0,4.85,0),(1,1,2.2))
        part((0,4.59,-1.4),(1,1.15,.8),x=23)
    elif cat=='Scorpion':
        part((0,1,0),(2,1.9,2))
        part((0,1.98,1.38),(2,2,.98))
        part((0,3.21,.86),(1,.6,2))
        for i in (-1,1):
            part((i*1.16,2.31,-.56),(2.5,.4,1),'t')
            part((i*.59,2.72,-.55),(.91,.42,.91),cylinder=True)
            part((i*2.36,1.82,-.62),(.81,1.18,.86))
            part((i*2.48,1.02,-1.17),(1.8,.95,1.96))
            part((i*2.89,1.84,-.96),(.94,.8,1.57))
    else:raise ValueError('No reviewed proxy')
    return items

def graph(items):
    lo=np.stack([v.min(0) for v,_,_ in items]);hi=np.stack([v.max(0) for v,_,_ in items])
    gap=np.maximum(lo[:,None]-hi[None],lo[None]-hi[:,None]).clip(0)
    adj=(np.linalg.norm(gap,axis=2)<.27).astype(np.float32)
    np.fill_diagonal(adj,0)
    return adj
def view(items,yaw,elev,roll,N=96):
    a,b,t=np.deg2rad([yaw,elev,roll]);sa,ca,sb,cb=np.sin(a),np.cos(a),np.sin(b),np.cos(b)
    basis=np.array([[ca,0,-sa],[-sa*sb,-cb,-ca*sb],[-sa*cb,sb,-ca*cb]])
    basis[:2]=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@basis[:2]
    vs=np.concatenate([v for v,_,_ in items])@basis.T
    mid=(vs.max(0)+vs.min(0))/2;scale=N*.89/np.ptp(vs,0)[:2].max()
    polys=[];inks=[]
    for i,(v,tri,_) in enumerate(items,1):
        p=(v@basis.T-mid)*scale
        p[:,:2]+=N/2
        polys.append(p[tri]);inks.extend([[i,0,0]]*len(tri))
    p=np.concatenate(polys)
    return depth.render(N,p[:,:,:2],p[:,:,2],np.uint8(inks),0)[:,:,0].copy()
def library(cat):
    items=solids(cat)
    angles=[(a,e,r) for a in range(0,360,12) for e in (7,22,37,52,67,82) for r in (-12,0,12)]
    ids=np.stack([view(items,*param) for param in angles])
    colors=np.array([[127]*3]+[i[2] for i in items])
    return ids,colors,graph(items),angles
