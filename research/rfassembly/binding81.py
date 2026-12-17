"""One direction between two assembly conventions, verified against the visible physical position."""
from lab81 import *
from build81 import DEST
from struct import unpack
from scipy.optimize import linear_sum_assignment
from books37 import model37,layout37,book37
import itertools
def mobile(root=DEST):
    path=root/'Assets/Yaneodo/Resources/AssemblyParts.bytes'
    assert path.resolve()==path
    parts=[];stages={}
    with path.open('rb')as f:
        def num():return unpack('<i',f.read(4))[0]
        def title():return f.read(num()).decode()
        assert f.read(4)==b'RBP1'
        for _ in range(num()):
            k=num();stop=f.tell()+k
            name=title().split('.')[0]
            color=unpack('<fff',f.read(12));n=num();q=num()
            pts=np.frombuffer(f.read(4*n),dtype='<f4').reshape(-1,3)*[2500,-2500,2500]
            assert f.tell()+4*q==stop
            f.seek(stop)
            parts.append(NS(name=name,pts=pts,col=color,center=(pts.min(0)+pts.max(0))/2,size=np.ptp(pts,axis=0)))
        for _ in range(num()):
            k=title()
            stages[k]=[num()for j in range(num())]
        assert not f.read(1)
    return parts,stages
def canonical(g):
    xyz=g.x*g.diameter+g.origin
    lo=np.full((g.count+1,3),1.e6);hi=np.full_like(lo,-1.e6)
    pt=xyz[g.t]
    np.minimum.at(lo,g.owner,pt.min(1));np.maximum.at(hi,g.owner,pt.max(1))
    return (lo[1:]+hi[1:])/2,hi[1:]-lo[1:]
def rotations():
    for axis in itertools.permutations(range(3)):
        for sign in itertools.product([-1,1],repeat=3):
            matrix=np.eye(3)[:,list(axis)]*np.float64(sign)
            if np.linalg.det(matrix)>.5:yield matrix
ROT=list(rotations())
DEFAULT=np.float64([[0,0,-1],[0,1,0],[1,0,0]])
ROT=sorted(ROT,key=lambda a:np.linalg.norm(a-DEFAULT))
def evaluate(g,parts,refs):
    assert len(refs)==g.count
    xyz,size=canonical(g)
    actual=np.asarray([parts[abs(p)-1].center for p in refs])
    dims=np.asarray([parts[abs(p)-1].size for p in refs])
    labels=np.array([q['part']for q in g.rows])
    names=np.array([parts[abs(p)-1].name for p in refs])
    added=np.isin(np.arange(1,g.count+1),g.added)
    active=np.greater(refs,0)
    assert added.sum()==active.sum()
    def dist(a,b):return np.linalg.norm(a[:,None]-b[None],axis=-1)
    def estimate(r):
        c=xyz@r
        box=dist(size@abs(r),dims)
        pos=dist(c-c.mean(0),actual-actual.mean(0))
        penalty=5.*(labels[:,None]!=names[None])+1.e4*(added[:,None]!=active[None])
        _,ii=linear_sum_assignment(pos+box*.5+penalty)
        shift=np.median(actual[ii]-c,axis=0)
        pos=dist(c+shift,actual)
        _,ii=linear_sum_assignment(pos+box*.5+penalty)
        x=np.arange(len(ii));p=pos[x,ii];b=box[x,ii]
        score=(np.minimum(p,80)+np.minimum(b,80)*.5+penalty[x,ii]).mean()
        return float(score),p,b,ii,shift
    best=None
    for j,r in enumerate(ROT):
        rec=estimate(r)
        if best is None or rec[0]+.002<best[0]:best=(*rec,j)
        if best[0]<.001:break
    score,p,b,ii,offset,j=best
    index=np.flatnonzero(active)
    positions={int(k):i for i,k in enumerate(index)}
    data=[]
    for n in g.added:
        k=n-1
        data.append(dict(slot=int(n),uid=g.rows[k]['uid'],design=str(labels[k]),reference=g.rows[k]['source'],
            mobile=str(names[ii[k]]),target=positions[int(ii[k])],actual=int(ii[k]),
            center=round(float(p[k]),3),box=round(float(b[k]),3)))
    assert sorted(a['target']for a in data)==list(range(len(data)))
    return dict(rot=j,score=round(score,3),translation=offset.round(2).tolist(),links=data)
def compute():
    a,stages=mobile();summary={}
    for k in book37('build'):
        g=model37(k);summary[k]=evaluate(g,a,stages[k])
    return summary
def stats(q):
    rows=[b for a in q.values()for b in a['links']]
    print(len(q),len(rows),'reordered',sum(k['target']!=i for a in q.values()for i,k in enumerate(a['links'])))
    print('orientation',Counter(k['rot']for k in q.values()))
    print('alias',Counter((k['design'],k['mobile'])for k in rows if k['design']!=k['mobile']))
    print('errors',[(s,k['uid'],k['center'],k['box'])for s,a in q.items()for k in a['links']if k['center']>2.01 or k['box']>4.01][:15])
    print('distribution',[(k,sum(v['center']<=k and v['box']<=k for v in rows))for k in [.3,1,2,4,8,12,25,50,100]])
    print('links',[(s,[x['target']for x in q[s]['links']])for s in ['truck-11','truck-14','truck-40']])
if __name__=='__main__':
    q=compute();stats(q)
    freeze(V/'assembly'/'measured.json',q)
