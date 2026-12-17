"""CPU alignment and surface projection, identical camera equations in the APK."""
from pose84 import *
from engine84 import filehash
from mobile84 import SPLIT,fetch
@lru_cache(4)
def mesh84(key):
    g=shape84(key)
    return np.ascontiguousarray(g.x,'f'),np.ascontiguousarray(np.column_stack([g.t,g.owner]),'i')
def pairs(*arrays):return [a for x in arrays for a in (address(x),x.size)]
def mats84(key):return pairs(atlas84(key),*mesh84(key))
class Fine84(Align84):
    def __init__(self,source='fine84'):
        super().__init__(source)
        self.scratch=np.empty(1700000,'f')
        self.dll.fine84.argtypes=[ptr,integer]*8+[integer];self.dll.fine84.restype=integer
        self.dll.draw84.argtypes=[ptr,integer]*6+[integer];self.dll.draw84.restype=integer
    def fine(self,key,rgb,mask,q,limit=3):
        if not len(q):return q
        out=np.empty_like(q)
        rc=self.dll.fine84(*mats84(key),*pairs(source84(rgb,128),mask,q,self.scratch,out),limit)
        assert rc==len(q),(rc,key)
        return out
    def project(self,key,p,size=384):
        out=np.empty((2,size,size),'i')
        rc=self.dll.draw84(*mats84(key),*pairs(p,self.scratch,out),size)
        assert rc==0,rc
        return out
def rate84(rgb,k,t,v,engine):
    g=shape84(k)
    start=time.perf_counter()
    m,coarse=engine.solve(k,rgb)
    mid=time.perf_counter()
    fine=engine.fine(k,rgb,m,coarse)
    if not len(fine):return np.array([180,180,180,384,384,384,0,0,0,0,0,0.,0,0])
    orig=coarse[np.argmax(coarse[:,13])]
    oc=engine.project(k,fine[0])
    end=time.perf_counter()
    xy=g.x[::max(1,len(g.x)//800)]
    ang=np.array([orienterr(p,t.p)for p in fine])
    cfg=np.array([gerr84(xy,p,t.p)for p in fine])
    visible=oc[0]==t.slot
    overlap=iou84(t.ids==t.slot,visible)
    est=engine.project(k,t.p)
    measured=iou84(t.ids==t.slot,est[0]==t.slot)
    return np.array([orienterr(orig,t.p),ang[0],ang.min(),gerr84(xy,orig,t.p),cfg[0],cfg.min(),
      overlap,measured,iou84(oc[0],t.ids),fine[0,13],fine[0,15],fine[0,13]-fine[1,13]if len(fine)>1 else 0,(mid-start)*1000,(end-mid)*1000])
def test_fine84():
    init82();engine=Fine84();rows=[]
    for (k,j,images),(k2,j2,a)in zip(inputs84('dev'),truth84('dev'),strict=True):
        assert k==k2 and j==j2
        for v,rgb in enumerate(images):
            rows.append(rate84(rgb,k,a,v,engine))
    rows=np.array(rows)
    print('angles <15',np.sum(rows[:,:3]<15,0),'projection <12 / 6',np.sum(rows[:,3:6]<12,0),np.sum(rows[:,3:6]<6,0))
    print('median',np.median(rows,axis=0).round(3),'mean',np.mean(rows,0).round(3))
    for select in [rows[::2],rows[1::2]]:
        print('slot IoU >.5',np.sum(select[:,6]>.5),'of',len(select),'projected',np.sum(select[:,7]>.9),'time',np.sum(select[:,-2:],1).mean().round(2))
def development_real84():
    init82();e=Fine84();stats=[]
    for row in fetch('dev',labels=False):
        rgb=row.hi;key=row.stage
        m,a=e.solve(key,rgb)
        t=e.fine(key,rgb,m,a)
        if len(t):
            ids=e.project(key,t[0])
            u=shape84(key)
            stats.append([t[0,13],t[0,15],len(np.intersect1d(np.unique(ids[0]),u.added)),len(u.added),t[0,13]-t[1,13]if len(t)>1 else 0])
        else:stats.append([0,0,0,len(shape84(key).added),0])
    print('real dev 18 shape only, no truth claims. median',np.median(stats,0).round(3),'p10',np.quantile(stats,.1,axis=0).round(3))
if __name__=='__main__':test_fine84();development_real84()
