"""Construct a second, label-free camera guess using the preceding *geometry*.
For every applicable 31146 request, solve both poses; only then ask the target verifier.
"""
from return48 import (checker48,records48,LOCK48,PLAN48,closed48,NS,P,np,sys,read09,frozen_file,sha09,codes24,
                      book37,model37,inputs38,offered38,recovered38,subset38,perf_counter,plain38,transfer39,
                      save30,load30)
from expected38 import fit38
from books37 import layout37
from functools import lru_cache
from collections import Counter
U49=P/'v49'
INITIAL49=U49/'predetermined.json'
SEAL49=U49/'sealed.json'
TRIALS49=['past','forward','build']
RULE49=dict(
    objective='Can a camera hypothesis fitted to the preceding geometry help when a new module is missing? Inspect the full intended shape in both cases. Use existing 31146 regression only. Do not treat it as new data.',
    setup='Compare frozen v39 in PC preview to the preselected 45 interpolation. For every request inspect the target with (1) its own camera estimate, (2) the previous one lifted to target coordinates, (3) the higher of the two fitted image alignment merits, ties stay direct. If no rigid predecessor exists, keep the direct decision. Never choose using the suspected error, its score or the ground truth.',
    goals='Original requests include 657 simulations and 106 anonymized photographs. Also shift the intended goal forward by one wherever physical slot assignments, poses and shapes for all previous parts are preserved, and the new stage focus matches the added set exactly. Run this on every qualifying historical photograph regardless of label. Score the shifted goal only on records independently annotated as a single normal stage. A difference normally concerns an entire newly added group. Visibility unknown. No physical pixel truth.',
    grading='Give counts including normal alarm rate, alert on intended group and strict display guard. Compare paired same-image A and A+B outcomes. Also record the purely geometric preference for a predecessor, a decoupled control. Report anonymous aggregates only. No operating point or UI update.',
    automatic=False)
@lru_cache(None)
def transition49(k):
    d=layout37(k)
    bank={q['uid']:(q['center'],q['rot'],q['design'],q['color'])for q in d['rows']}
    assert len(bank)==len(d['rows'])
    added={d['rows'][int(n)-1]['uid']for n in d['added']}
    return bank,added
@lru_cache(None)
def links49():
    tbl={}
    names=book37('build')
    for p,t in zip(names,names[1:]):
        if p.split('-')[0]!=t.split('-')[0]:continue
        pre,_=transition49(p);now,focus=transition49(t)
        if set(pre)<set(now)and set(now)-set(pre)==focus and all(pre[n]==now[n]for n in pre):
            tbl[p]=t
    assert len(tbl)==83 and len(set(tbl.values()))==len(tbl)
    return tbl
def plan49():
    assert read09(LOCK48)==closed48()
    source=read09(PLAN48)
    assert source['primary']=='interior'
    return dict(procedure=RULE49,weights={name:source['engines'][name]for name in ['v39',source['primary']]},
                registration=links49(),inputs=sha09(LOCK48),program=codes24('predecessor49 return48 refocus35 books37 expected38 vote39 surface38 verify38'))
def engine49():
    m=checker48()
    return NS(nets={k:m.nets[k]for k in ['v39',m.primary]},cuts=m.cuts)
def lift49(g,b,q):
    # q maps a row vector in the coordinate system for b to camera space.
    # Scale all three camera coordinates together. The focal parameter stays unchanged.
    r=q['rot']
    a=(g.origin.astype('d')-b.origin.astype('d'))/g.diameter
    v=q['t'].astype('d')*(b.diameter/g.diameter)+np.einsum('i,nkij->nkj',a,r)
    # Check exact projection identity on a physical point for every pose hypothesis.
    world=b.origin.astype('d')+np.float64([.17,-.21,.03])*b.diameter
    u=((world-b.origin)/b.diameter)@r+q['t']
    w=((world-g.origin)/g.diameter)@r+v
    assert np.max(np.abs(u*b.diameter-w*g.diameter))<1e-4
    ok=((g.x@r[:,0,:,2].T).min(0)+v[:,0,-1])>.01
    return dict(q,t=v.astype(q['t'].dtype)),ok
def targets49(z):
    old=offered38('past'if z=='forward'else z)
    if z=='forward':return [links49().get(k)for k in old.target]
    return list(old.target)
def stack49(blocks):
    return {k:np.concatenate([b[k]for b in blocks])for k in blocks[0]}
def alternative49(z,machine):
    assert read09(INITIAL49)==plan49()
    parent='past'if z=='forward'else z
    task,rgb,obs=inputs38(parent);labels=np.array(targets49(z),object)
    inverse={v:k for k,v in links49().items()};tic=perf_counter()
    done=0;written={}
    for goal in book37(task.book):
        ix=np.flatnonzero(labels==goal)
        if not len(ix)or goal not in inverse:continue
        pre=inverse[goal];f=U49/z/(goal+'.npz');j=f.with_suffix('.json')
        if not j.exists():
            g=model37(goal);b=model37(pre)
            source=pre if z=='forward'else goal
            refit=g if z=='forward'else b
            orig=recovered38(parent,source)
            assert np.array_equal(ix,orig.pop('indices'))
            chunks=[]
            for start in range(0,len(ix),8):
                idx=slice(start,start+8);ids=ix[idx]
                fresh=fit38(refit,rgb[ids],subset38(obs,ids))
                saved=subset38(orig,idx)
                direct,prev=(fresh,saved)if z=='forward'else(saved,fresh)
                moved,valid=lift49(g,b,prev)
                old=direct['tuned_quality'][:,0];alt=prev['tuned_quality'][:,0]
                # A point behind the camera is inadmissible even if its 2D extrapolation seems plausible.
                for name in ('rot','t','focal','quality','signals'):
                    moved[name]=np.where(valid.reshape((-1,)+(1,)*(moved[name].ndim-1)),moved[name],direct[name])
                assert np.isfinite(alt).all()and np.isfinite(old).all()
                rec=dict(rows=ids,base=old,prior=alt,valid=valid,prefer=valid&(alt>old))
                for desc,cam in [('previous',moved),('direct',direct)]:
                    if desc=='direct'and z!='forward':continue
                    out=plain38(transfer39(g,rgb[ids],obs['combined'][ids],cam,machine))
                    rec.update({desc+'/'+k:t for k,t in out.items()})
                chunks.append(rec)
            data=save30(f,stack49(chunks),U49)
            frozen_file(j,dict(reference=sha09(INITIAL49),data=data,n=len(ix)))
        info=read09(j)
        assert info['reference']==sha09(INITIAL49)and info['data']==sha09(f)and info['n']==len(ix)
        written[goal]=sha09(j)
        done+=len(ix)
        if len(written)==1 or len(written)%5==0:print('lift',z,len(written),done,round(perf_counter()-tic,1),'s',flush=True)
    assert done==sum(k in inverse for k in labels)
    frozen_file(U49/(z+'.json'),dict(plan=sha09(INITIAL49),records=written,total=done))
    print('completed',z,done,flush=True)
def certified49():
    assert read09(INITIAL49)==plan49()
    result={}
    for z in TRIALS49:
        index=U49/(z+'.json');meta=read09(index)
        assert meta['plan']==sha09(INITIAL49)
        for name,signature in meta['records'].items():
            f=U49/z/(name+'.json')
            assert signature==sha09(f)and read09(f)['data']==sha09(f.with_suffix('.npz'))
        result[z]=sha09(index)
    return result
if __name__=='__main__':
    engine=None
    for cmd in sys.argv[1:]:
        if cmd=='prepare':
            assert not SEAL49.exists()
            frozen_file(INITIAL49,plan49())
        elif cmd in TRIALS49:
            if engine is None:engine=engine49()
            alternative49(cmd,engine)
        elif cmd=='seal':frozen_file(SEAL49,certified49())
        else:raise ValueError(cmd)
