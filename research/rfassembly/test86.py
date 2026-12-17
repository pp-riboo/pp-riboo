"""Run the Android native functions on the same RGB and CAD, including uncertainty."""
from phone85 import *
from engine84 import build84 as compile
from bench84 import B
from functools import lru_cache
from pathlib import Path
Q=P/'v86'
@lru_cache(3)
def signs86(key):
    g=shape84(key)
    return np.int32(np.where(g.skip,-g.added,g.added))
def group86(k):return k.split('-')[0]
def family86(k):return [a for a in stages84() if group86(a)==group86(k)]
class Camera86(Phone85):
    def __init__(self,src='scan86'):
        super().__init__(src)
        self.check=np.frombuffer((M/'android/Compare85.bytes').read_bytes(),'u1')
        self.dll.scan86.argtypes=[ptr,integer]*10;self.dll.scan86.restype=integer
        self.dll.start86.argtypes=[ptr,integer]*3;self.dll.start86.restype=integer
        self.dll.rank86.argtypes=[ptr,integer]*3;self.dll.rank86.restype=integer
    def photo(self,key,rgb,slot=0):
        small=source84(rgb,384)
        slots=signs86(key)
        reply=np.zeros(20+32*len(slots),'f')
        ids=np.zeros((2,384,384),'i')
        rc=self.dll.scan86(*mats84(key),*pairs(self.weight,self.check,small,slots,self.scratch,ids,reply))
        assert rc>=0 and np.isfinite(reply).all(),(key,rc)
        return NS(p=reply[:20],q=reply[20:].reshape(-1,32),slots=slots,raw=reply,id=ids[0],other=ids[1],key=key)
    def identify(self,key,rgb,atlases=None):
        rc=self.dll.start86(*pairs(self.weight,source84(rgb,384),self.scratch))
        if rc<=0:return []
        result=[];out=np.zeros(3,'f')
        for k in family86(key):
            a=atlas84(k) if atlases is None else atlases[k]
            rc=self.dll.rank86(*pairs(a,self.scratch,out))
            assert rc>=0,(k,rc)
            if rc:result.append((k,*map(float,out)))
        return sorted(result,key=lambda s:-s[1])
def parity86():
    init82();e=Camera86()
    test=list(inputs84('dev'))[::7]
    print('scan',len(test))
    dt=[]
    for k,j,images in test:
        for im in images:
            t=time.time();s=e.photo(k,im);dt.append(time.time()-t)
            raw,ids=e.raw(k,im)
            assert np.max(abs(s.p-raw['p']))<.001 and np.array_equal(s.id,ids[0])
            pc=np.stack([e.score(x)for x in raw['x']])
            visible=s.q[:,29]>0
            assert np.allclose(pc[visible],s.q[visible,20:28],atol=.0001)
    print('ms',np.round(np.quantile(dt,[.1,.5,.9]),4)*1000)
    k,j,images=test[2]
    t=time.time();v=e.identify(k,images[0]);print('timing with loading',round(time.time()-t,3),'s',k,[a[0]for a in v[:5]])
def rowstat(s):
    x=np.where(s.q[:,29]>0,s.q[:,28],-1)
    i=int(np.argmax(x));return i,x[i]
def inspect86():
    from refit85 import candidates85
    init82();e=Camera86()
    stats=defaultdict(list)
    for k,q,label in candidates85('dev'):
        truth=int(q['target'])
        for j in [0,1]:
            prob=np.stack([e.score(im)for im in q['x'][j]])
            score=prob[:,1:6].sum(1)
            f=q['p'][j]
            keep=valid85(q['aux'][j],q['skip'])&(prob[:,6:8].sum(1)<.4)&(f[13]>=.54)&(f[15]>=.69)
            s=-1 if not keep.any()else score[keep].max()
            def put(key,i):stats[key].append([s,float(keep.all()),float(keep[i]),score[i],prob[i,0],f[13],f[15],q['iou'][j],f[17]])
            if j==0:put('normal',truth)
            elif label==6:put('covered',truth)
            elif label==1:put('missing',truth)
            else:put('other',truth)
    for key,lines in stats.items():
        a=np.float32(lines);print(key,len(a),'all ready and max cutoff',[(c,int(((a[:,1]>0)&(a[:,0]<c)).sum()))for c in [.12,.18,.25,.35,.45,.6,.8,.914]])
        print(np.quantile(a,[.1,.5,.9],axis=0).round(3))
    for s in fetch('dev'):
        o=e.photo(s.stage,s.hi);i,x=rowstat(o)
        print(s.stage,s.truth.kind,'peel',np.round(o.p[[13,15,17]],3),'vis',o.q[:,29].astype(int).tolist(),'max',round(float(x),3),'normal',np.round(o.q[:,20],2).tolist()[:6])
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='parity':parity86()
        if cmd=='stats':inspect86()
