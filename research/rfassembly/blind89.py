"""Post-lock generated test, never imported by training. No physical captures.
All scores use the native phone decision and independently resized photographs.
"""
import sys,hashlib,time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from pilot88 import Preview88,geometry88,generate,iou84,init82,check86,repair87
from atlas84 import P,M,src,json84,rd,filehash
from rules89 import A89,RUN,plan,stable
OUT=A89/'fixed'
RULES=A89/'rules.json'
LOCK=RUN/'decision.json'
ARMS=('baseline','control','twins')
def seal():
    check86()
    decision=rd(LOCK)
    assert decision['recipe']==filehash(RUN/'recipe.json')
    r=rd(RULES)
    assert r==plan()
    for name in ARMS:assert filehash(RUN/(name+'.bytes'))==decision['arms'][name]['engine']
    assert filehash(RUN/'baseline.bytes')==r['baseline']
    assert rd(RUN/'recipe.json')['source']==src('train89','rules89','twins89','student85','refit85','stress86','mobile84','augment86','phone85','patch85')
    json84(A89/'independent-protocol.json',dict(lock=filehash(LOCK),rules=filehash(RULES),
        code=src('blind89','pilot88','bench84','practice87','release86','kit88'),ready=filehash(P/'v88/ready.json'),
        blind='Post-decision, synthetic-only, all predeclared views. Geometry-based frame generation independent from detector. Same unmodified camera, decision code, threshold, masks, slots and RGB input across all arms. Denominator includes every fit failure. For an exact hit only, evaluate both the original clean view and a simulated separate after-repair picture with a 1.8 to 5.8 degree camera offset. Exact occurrence plus .50 mask IoU required again to count recovery. No validation or calibration using this test. Small = fewer than 350 visible pixels before deletion out of 384 x 384. Repeated = at least one added position shares the target design. Counts not independent between views or steps.'))
    return r
@lru_cache(1)
def phone():
    m=Preview88()
    assert m.cut==rd(RULES)['threshold']and not m.average
    weights={name:np.frombuffer((RUN/(name+'.bytes')).read_bytes(),'u1') for name in ARMS}
    assert all(len(w)==len(m.check)for w in weights.values()) and np.array_equal(weights['baseline'],m.check)
    return m,weights
def arm(m,k,q,after):
    clean=m.look(k,q['images'][0])
    err=m.look(k,q['images'][1])
    pos=q['slot']
    overlap=iou84(err.id==pos,q['ids']==pos)
    review=err.status=='REVIEW'
    assert clean.status in ['HOLD','QUIET','REVIEW']and err.status in ['HOLD','QUIET','REVIEW']
    correct=review and err.focus>=0 and int(err.slots[err.focus])==pos and overlap>=.5
    data=dict(n=1,fp=int(clean.status=='REVIEW'),normal_hold=int(clean.status=='HOLD'),normal_quiet=int(clean.status=='QUIET'),
        hit=int(correct),wrong=int(review and not correct),quiet=int(err.status=='QUIET'),hold=int(err.status=='HOLD'),
        target_iou_ok=int(overlap>=.5),clean_match=0,after_match=0,after_full=0,unsafe_match=0)
    idx=q['occurrence'];assert err.slots[idx]==pos
    if err.result[5]==1:why='pose'
    elif overlap<.5:why='projection'
    elif err.q[idx,29]<=0 or err.q[idx,0]<32 or err.q[idx,4]<.015 or err.q[idx,26]+err.q[idx,27]>=.4:why='hidden'
    elif correct:why='hit'
    elif review:why='other'
    else:why='uncertain'
    data['cause_'+why]=1
    if correct:
        co=m.decide(clean,err.focus)
        data['clean_match']=int(int(co[0])in(4,5)and iou84(clean.id==pos,q['ids']==pos)>=.5)
        reread=m.look(k,after[0],err.focus)
        ok=iou84(reread.id==pos,after[1])>=.5
        clear=int(reread.result[0])in(4,5)
        data.update(after_match=int(ok and clear),after_full=int(ok and int(reread.result[0])==4),
                    unsafe_match=int(clear and not ok))
    return data
def cases(num):
    doc=OUT/(num+'.json');sig=filehash(A89/'independent-protocol.json')
    if doc.exists():
        result=rd(doc)
        assert result['protocol']==sig
        return result
    rules=rd(RULES)
    m,weights=phone()
    total=defaultdict(Counter);wins=defaultdict(Counter);skips=0;digest=hashlib.sha256();count=0
    for k in rules['blind'][num]:
        g=geometry88(k)
        for j in rules['blind_views']:
            seed=int(stable(k+'-v'+str(j))[:8],16)
            rng=np.random.default_rng(seed)
            q=generate(g,rng,j)
            if q is None:
                skips+=1;continue
            pos=q['slot']
            after=repair87(g,q['p'],pos,rng,int(rng.integers(4,1<<29)))
            digest.update(q['images'].tobytes());digest.update(after[0].tobytes());count+=1
            small=int((q['ids']==pos).sum())<350
            repeated=sum(g.design[o]==g.design[pos] for o in g.added)>1
            same=sum(np.max(np.abs(g.palette[o]-g.palette[pos]))<4 for o in g.added)>1
            groups=['all']+(['small']if small else[])+(['twins']if repeated else[])+(['colour']if same else[])
            scores={}
            for name in ARMS:
                m.check=weights[name]
                scores[name]=arm(m,k,q,after)
                for key in groups:total[name+'/'+key].update(scores[name])
            assert len({row['target_iou_ok']for row in scores.values()})==1
            for a,b in [('control','baseline'),('twins','baseline'),('twins','control')]:
                for measure in ['hit','fp','wrong','after_match']:
                    delta=scores[a][measure]-scores[b][measure]
                    wins[a+' vs '+b+'/'+measure].update(more=int(delta==1),less=int(delta==-1),both=int(scores[a][measure]*scores[b][measure]))
    res=dict(protocol=sig,kit=num,frame_digest=digest.hexdigest(),skip=skips,pairs=count,
             counts={k:dict(v)for k,v in total.items()},paired={k:dict(v) for k,v in wins.items()})
    assert skips+count==len(rules['blind'][num])*len(rules['blind_views'])
    json84(doc,res)
    return res
def run(n):
    assert 1<=n<=5
    init82();rules=seal();t=time.monotonic()
    records={};summary=defaultdict(Counter);gains=defaultdict(Counter)
    with ProcessPoolExecutor(n,initializer=init82)as pool:
        for r in pool.map(cases,rules['blind']):
            records[r['kit']]=r
            for key,v in r['counts'].items():summary[key].update(v)
            for key,v in r['paired'].items():gains[key].update(v)
            print('products',len(records),'pairs',summary['baseline/all']['n'],'elapsed',int(time.monotonic()-t),flush=True)
    assert list(records)==list(rules['blind'])
    for a in ARMS:
        s=summary[a+'/all'];print(a,dict(s))
        assert s['n']==s['hold']+s['quiet']+s['hit']+s['wrong']==s['fp']+s['normal_hold']+s['normal_quiet']
        assert sum(v for k,v in s.items()if k.startswith('cause_'))==s['n']and s['cause_hit']==s['hit']
    for key,val in gains.items():
        pair,measure=key.split('/');a,b=pair.split(' vs ')
        assert val['more']+val['both']==summary[a+'/all'][measure]and val['less']+val['both']==summary[b+'/all'][measure]
    json84(A89/'independent-report.json',dict(protocol=filehash(A89/'independent-protocol.json'),
        data={a:filehash(OUT/(a+'.json'))for a in records},skipped=sum(r['skip']for r in records.values()),
        aggregate={k:dict(v)for k,v in summary.items()},paired={k:dict(v)for k,v in gains.items()},
        selection=rd(LOCK)['candidate'],apk_changed=False))
if __name__=='__main__':run(int(sys.argv[1]))
