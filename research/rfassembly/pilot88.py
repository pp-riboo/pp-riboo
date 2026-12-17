"""Frozen mobile model compatibility check on newly connected 3D guides.
Control illustrations and audit positions are disjoint. No claim that a historical
OMR family was never seen by another training run. No real image labels here.
"""
from practice87 import *
from kit88 import KITS,ROWS,F,FILES,geometry88,library88,GUIDES
from functools import lru_cache
from collections import Counter
from hashlib import sha256
from types import SimpleNamespace
import json,ctypes
def stable(s):return int.from_bytes(sha256(('p88-v1-'+s).encode()).digest()[:4],'little')
def selections(number):
    layers=KITS[number]['stages']
    eligible=[s['id']for s in layers if s['total']>1 and s['count']>0]
    groups=np.array_split(eligible,4)
    test=[str(min(g,key=stable))for g in groups if len(g)>0]
    train=[q for q in eligible if q not in test]
    assert len(test)==4 and train and not set(test)&set(train)
    return test,train
def protocol():
    check86()
    data=rd(F/'ready.json')
    assert len(data['rows'])==543 and data['parts']==filehash(F/'products.json') and data['history']==filehash(F/'history.json')
    for rec in data['rows']:assert filehash(FILES/(rec['key']+'.bytes'))==rec['sha']
    q=dict(engine=filehash(LOCK),code=src('pilot88','kit88','bench84','release86'),assets=filehash(F/'ready.json'),
      evaluation={n:selections(n)[0]for n in KITS},policy='First usable visible removal from a deterministic camera generator. Four steps stratified by guide quartiles per product, three independent views per step. Strict hit requires matching occurrence AND IoU >= .50. Search on the first pair only per step. Never use study steps for illustrations. Selection of a camera uses only geometry, not performance. No adaptation or calibration. All ARM model weights/thresholds unchanged. Synthetic CAD rehearsal, not a new product real-world estimate.')
    json84(F/'pilot-policy.json',q)
    return q
@lru_cache(22)
def packed(key):
    b=gzip.decompress((FILES/(key+'.bytes')).read_bytes())
    assert b[:4]==b'RBA4'
    return np.frombuffer(b,'u1')
@lru_cache(4)
def mesh88(key):
    g=geometry88(key)
    return np.ascontiguousarray(g.x,'f'),np.ascontiguousarray(np.column_stack([g.t,g.owner]),'i'),np.ascontiguousarray(g.added,'i')
class Preview88(Preview86):
    def look(self,key,rgb,prior=-1):
        a=packed(key);xyz,tri,slots=mesh88(key)
        small=source84(rgb,384)
        raw=np.zeros(20+32*len(slots),'f')
        ids=np.zeros((2,384,384),'i')
        rc=self.dll.read86(*pairs(a,xyz,tri,self.weight,self.check,small,slots,self.scratch,ids,raw),self.average)
        assert rc>=0 and np.isfinite(raw).all(),(key,rc)
        r=SimpleNamespace(raw=raw,p=raw[:20],q=raw[20:].reshape(-1,32),id=ids[0],rear=ids[1],key=key,slots=slots)
        self.decide(r,prior)
        return r
    def search(self,number,rgb):
        image=source84(rgb,384)
        rc=self.dll.start86(*pairs(self.weight,image,self.scratch))
        assert rc>=0
        if rc==0:return []
        order=[];out=np.zeros(3,'f')
        for s in KITS[number]['stages']:
            k=s['id'];a=packed(k)
            rc=self.dll.rank86(*pairs(a,self.scratch,out))
            assert rc>=0
            if rc:order.append((k,float(out[0])))
        order.sort(key=lambda s:(-s[1],s[0]))
        verified=[]
        for k,_ in order[:8]:
            p=self.look(k,rgb).p
            if p[13]>=.54 and p[15]>=.69:verified.append((k,float(p[13])))
        verified.sort(key=lambda s:(-s[1],s[0]))
        return [x[0]for x in verified[:3]]
@lru_cache(1)
def v88():
    return Preview88()
def cases88(number):
    tests,illustrations=selections(number)
    assert tests==rd(F/'pilot-policy.json')['evaluation'][number]
    out=F/'review'/(number+'.json')
    if out.is_file():return rd(out)
    v=v88();summary=Counter()
    for key in tests:
        g=geometry88(key)
        for j in (0,1,4):
            rng=np.random.default_rng(stable(key+'-test-'+str(j)))
            q=generate(g,rng,j)
            if q is None:summary['generator_skip']+=1;continue
            a,b=q['images']
            if j==0:
                for x in (a,b):
                    picks=v.search(number,x)
                    summary['search']+=1;summary['first']+=int(bool(picks)and picks[0]==key)
                    summary['top3']+=int(key in picks)
            # No ground truth at any detector input.
            clean=v.look(key,a)
            error=v.look(key,b)
            prediction=int(error.slots[error.focus])if error.status=='REVIEW'else -1
            p=error.focus
            second=v.decide(clean,p)if p>=0 else None
            pos=q['slot']
            correct=prediction==pos and iou84(error.id==pos,q['ids']==pos)>=.5
            summary['pairs']+=1
            summary['miss_alert']+=int(error.status=='REVIEW')
            summary['miss_hold']+=int(error.status=='HOLD')
            summary['exact']+=int(correct)
            summary['quiet_error']+=int(error.status=='QUIET')
            original=v.decide(clean,-1)[0]
            summary['normal_alarm']+=int(original==2)
            summary['normal_hold']+=int(original==0)
            if correct:
                ok=iou84(clean.id==pos,q['ids']==pos)>=.5
                summary['site_clear']+=int(ok and int(second[0])in (4,5))
                summary['stage_clear']+=int(ok and int(second[0])==4)
    doc=dict(model=filehash(LOCK),protocol=filehash(F/'pilot-policy.json'),kit=number,counts=dict(summary))
    json84(out,doc);return doc
def evaluate(workers):
    init82();protocol()
    total=Counter()
    with ProcessPoolExecutor(workers,initializer=init82)as pool:
        for row in pool.map(cases88,KITS):
            assert row['protocol']==filehash(F/'pilot-policy.json')and row['model']==filehash(LOCK)
            c=row['counts'];total.update(c)
            print(row['kit'],'data',c['pairs'],'exact',c['exact'],'false',c['normal_alarm'],'top3',c['top3'],'/',c['search'],flush=True)
    json84(F/'pilot-results.json',dict(protocol=filehash(F/'pilot-policy.json'),metrics=dict(total)))
    print('total',dict(total))
if __name__=='__main__':evaluate(int(sys.argv[1]))
