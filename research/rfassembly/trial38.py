"""Keep 10696, rendered 31146 and historical 31146 separate even for a one-prompt offline experiment."""
from verify38 import *
from sealed37 import ANSWERS37
from prelabels38 import PRIORAUDIT37
PRED38=S38/'predictions'
LOCK38=S38/'policy.json'
END38=S38/'completed.json'
COHORT38=['control','build','past']
SCORE38=dict(
  primary='Use the chosen 35 comparator on all parts. A success requires a correct top reference slot and a point inside the missing or changed projected region of a visually detectable case. Require a paired clean non-alert separately. Normal false alarms are measured on ALL nominal photographs.',
  controls='Compare against global refocused v33, local first-stage upper and behind, their continuations. Never select from 31146. Report the fixed 35 thresholds, the stricter threshold and the conditional suggestion gate. Restricting search to the added parts is a separate assisted task.',
  real='Use previously fixed visible association labels after prediction. 56 unambiguous normals. Separate 29 visible discrepancies from suspected, occluded, inherited and mismatched steps. Related part family credit is visual/text evidence only. No pixel ground truth. No approval, no client deployment.',
  observations='The same physical objects, mistakes, camera renders and source crops can repeat. The results do not constitute independent product-level replicates.')
def protocol38():
    verify_selected35()
    assert read09(PROTO38)==cameradesign38()
    primary,_=setting35('color')
    return dict(primary=primary,basis=sha09(SEAL35),book=sha09(ANSWERS37),references=sha09(PRIORAUDIT37),projection=GLOBAL38,
       cases=COHORT38,criteria=COMPARE38,stated=SCORE38,
       cameras={k:sha09(CAMERAS38/(k+'.json'))for k in COHORT38},
       code=codes24('expected38 trial38 verify38 surface38 prelabels38 grade38 choose35 palette35 localize35 crops35'))
def preflight38():
    frozen_file(LOCK38,protocol38())
    assert read09(LOCK38)==protocol38()
    print('manual verification plan fixed',flush=True)
def save_item38(d,ids,cases):
    records=plain38(cases)
    assert all(len(v)==len(ids)and np.isfinite(v).all()for v in records.values())
    return save30(d,dict(**records,rows=ids),S38)
def combine_records38(records):
    assert len(records)>0
    return {k:{name:np.concatenate([r[k][name]for r in records])for name in records[0][k]}for k in records[0]}
def predictbook38(z,eng):
    assert read09(LOCK38)==protocol38()and z in COHORT38
    tic=perf_counter()
    book,rgb,obs=inputs38(z)
    base=sha09(CAMERAS38/(z+'.json'));record=read09(CAMERAS38/(z+'.json'))
    assert book.signature==record['source']
    registry={};total=0
    for stage in record['records']:
        out=PRED38/z/(stage+'.npz');card=out.with_suffix('.json')
        pose=recovered38(z,stage)
        ids=pose.pop('indices')
        assert all(book.target[i]==stage for i in ids)
        if not card.exists():
            results=[]
            g=model37(stage)
            for k in range(0,len(ids),8):
                sl=slice(k,k+8);local=ids[sl]
                results.append(results38(g,rgb[local],obs['combined'][local],subset38(pose,sl),eng))
            digest=save_item38(out,ids,combine_records38(results))
            frozen_file(card,dict(hash=digest,protocol=sha09(LOCK38),source=base,n=len(ids)))
        meta=read09(card)
        assert meta['hash']==sha09(out)and meta['protocol']==sha09(LOCK38)and meta['source']==base and meta['n']==len(ids)
        registry[stage]=sha09(card);total+=len(ids)
        if len(registry)==1 or len(registry)%12==0:print('manual comparison',z,len(registry),'steps',total,'photographs',round(perf_counter()-tic,1),'s',flush=True)
    assert total==len(rgb)
    frozen_file(PRED38/(z+'.json'),dict(source=base,plan=sha09(LOCK38),records=registry,n=total,primary=eng.primary,all=eng.keys,cuts=eng.cuts))
    print('predictions complete',z,total,round(perf_counter()-tic,1),'s',flush=True)
def fetch38(z,key):
    log=read09(PRED38/(z+'.json'))
    f=PRED38/z/(key+'.npz');m=f.with_suffix('.json')
    assert log['source']==sha09(CAMERAS38/(z+'.json'))and log['plan']==sha09(LOCK38)and sha09(m)==log['records'][key]
    return load30(f,read09(m)['hash'])
def verifyforecast38():
    cfg=read09(LOCK38);assert cfg==protocol38()
    output={};cuts=None
    for z in COHORT38:
        log=PRED38/(z+'.json')
        data=read09(log)
        assert data['primary']==cfg['primary']
        if cuts is None:cuts=data['cuts']
        assert cuts==data['cuts']
        rows=[]
        for stage in data['records']:
            raw=fetch38(z,stage)
            rows.extend(raw['rows'].tolist())
            for k in data['all']:
                for h in COMPARE38['placement']:
                    p=branch34(raw,k+'+'+h)
                    assert p['confidence'].shape==(len(raw['rows']),2)
                    assert (p['number']<=layout37(stage)['total']).all()
                    assert ((p['alert'])==(p['confidence'][:,0]>=cuts[k]['ordinary'])).all()
                    assert ((~p['marked'])|p['alert']).all()
                    assert np.all((p['x']>=0)&(p['x']<384)&(p['y']>=0)&(p['y']<384))
        assert sorted(rows)==list(range(data['n']))
        output[z]=sha09(log)
    return dict(plan=sha09(LOCK38),outputs=output)
def finalize38():
    frozen_file(END38,verifyforecast38());print('all conditions fixed',flush=True)
if __name__=='__main__':
    eng=None
    for z in sys.argv[1:]:
        if z=='lock':preflight38()
        elif z=='certify':finalize38()
        elif z in COHORT38:
            if eng is None:eng=engines38()
            predictbook38(z,eng)
        else:raise ValueError('unknown evaluation')
