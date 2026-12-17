"""Test the mobile CPU path, with all code shared by native Android. No decoded camera annotations."""
from engine84 import Native84,ct,address,ptr,integer,BASE
from atlas84 import *
from bench84 import inputs84,truth84
from mobile84 import thumb84
from types import SimpleNamespace as NS
from functools import lru_cache
@lru_cache(4)
def atlas84(key):
    assert key in stages84()
    return np.frombuffer(gzip.decompress((D/(key+'.bytes')).read_bytes()),'u1')
def source84(rgb,size):
    assert rgb.dtype==np.uint8 and rgb.ndim==3 and rgb.shape[2]==3
    h,w=rgb.shape[:2];r=size/max(w,h)
    a,b=max(1,round(w*r)),max(1,round(h*r))
    x0=(size-a)//2;y0=(size-b)//2
    out=np.zeros((size,size,3),'u1')
    out[y0:y0+b,x0:x0+a]=cv2.resize(rgb,(a,b),interpolation=cv2.INTER_AREA if r<1 else cv2.INTER_LINEAR)
    return out
def pose_parts(p):
    r=p[:9].reshape(3,3)
    return r,np.float32([p[9]/p[11],p[10]/p[11],1])/p[12],2*p[11]/p[12]
def orienterr(a,b):
    return float(np.degrees(np.arccos(np.clip((a[:9]@b[:9]-1)/2,-1.,1.))))
def iou84(a,b):
    return float(((a>0)&(b>0)).sum()/max(1,((a>0)|(b>0)).sum()))
def tform84(x,p):
    return .5+(x[:,:2]*p[11]+p[9:11])/(1+x[:,2:]*p[12])
def gerr84(x,a,b):
    return float(384*np.linalg.norm(tform84(x@a[:9].reshape(3,3),a)-tform84(x@b[:9].reshape(3,3),b),axis=1).mean())
class Align84(Native84):
    def __init__(self,source='align84'):
        super().__init__(source)
        self.check=np.frombuffer((M/'android/Check85.bytes').read_bytes(),'u1')
        self.dll.score85.argtypes=[ptr,integer]*4;self.dll.score85.restype=integer
        self.dll.pose84.argtypes=[ptr,integer]*5;self.dll.pose84.restype=integer
    def score(self,raw):
        v=np.empty(8,'f')
        assert raw.shape==(24,24,12)and raw.dtype==np.uint8
        assert not self.dll.score85(address(self.check),len(self.check),address(raw),raw.size,address(self.mem),self.mem.size,address(v),8)
        return v
    def solve(self,key,rgb,hint=None):
        a=atlas84(key)
        im=source84(rgb,128)
        m=self.mask(im)if hint is None else hint
        assert m.shape==(128,128)and m.dtype==np.float32
        out=np.zeros((6,20),'f')
        rc=self.dll.pose84(address(a),len(a),address(im),im.size,address(m),m.size,address(self.mem),self.mem.size,address(out),out.size)
        assert 0<=rc<=6 and np.isfinite(out).all()
        return m,out[:rc]
def parity():
    from student85 import chosen85,down85,get83,torch
    net=chosen85()
    valid=down85(get83('dev',1))[::6].copy()
    a=Align84()
    got=np.stack([a.score(im)for im in valid])
    with torch.no_grad():
        pred=net(torch.tensor(valid).float().permute(0,3,1,2)/255.).softmax(1).numpy()
    error=np.max(abs(got-pred))
    print('Student parity',len(valid),error)
    assert error<.0001
def case84(key,rgb,truth,variant,engine):
    g=shape84(key);chosen=truth.ids if not variant else truth.observed
    start=time.time();m,res=engine.solve(key,rgb);dt=time.time()-start
    ref=cv2.resize(np.float32(chosen>0),(128,128),interpolation=cv2.INTER_AREA)>.5
    miou=iou84(m>.5,ref)
    if not len(res):return [miou,0,0,0,180,180,400,400,dt*1000]
    order=np.argsort(-res[:,13]);best=res[order[0]]
    verts=g.x[::max(1,len(g.x)//400)]
    ang=np.array([orienterr(p,truth.p)for p in res])
    geo=np.array([gerr84(verts,p,truth.p)for p in res])
    return [miou,best[13],best[15],len(res),ang[order[0]],ang.min(),geo[order[0]],geo.min(),dt*1000]
def develop84():
    init82();parity();engine=Align84()
    stats=[]
    for (k,j,images),(ref,ix,t)in zip(inputs84('dev'),truth84('dev'),strict=True):
        assert k==ref and ix==j
        for variant,rgb in enumerate(images):
            stats.append(case84(k,rgb,t,variant,engine))
    a=np.asarray(stats)
    print('count',len(a),'median',np.median(a,0).round(3),'mean',np.mean(a,0).round(3))
    print('angles<15',np.sum(a[:,4:6]<15,0),'projection<12',np.sum(a[:,6:8]<12,0))
    print('quantiles projected',np.quantile(a[:,6:8],[.1,.25,.5,.75,.90],axis=0).round(2))
    print('offline first photo',np.mean(a[::2],0).round(3))
if __name__=='__main__':develop84()
