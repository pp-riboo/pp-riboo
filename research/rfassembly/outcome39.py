"""One grading pass. Error localization on new products, counterfactual comparisons and historical photographs."""
from vote39 import *
from grade38 import sims38,past38
FINAL39=S39/'comparison.json'
def observed39(z):
    assert z in ('past','build')
    meta=read09(VOTES39/(z+'.json'))
    memory={};stage=[None]*meta['n']
    for key in meta['choices']:
        f=VOTES39/z/(key+'.npz')
        q=load30(f,read09(f.with_suffix('.json'))['hash'])
        indices=q.pop('rows')
        for i in indices:
            assert stage[i]is None
            stage[i]=key
        for name,x in q.items():
            if name not in memory:memory[name]=np.zeros((meta['n'],*x.shape[1:]),dtype=x.dtype)
            memory[name][indices]=x
    assert all(stage)
    return dict(primary=meta['selected'],all=list(meta['operating'])),memory,stage
def paired39(a,b,ca,cb,scope):
    # Bootstrap whole products. Multiple photos of a product are not independent.
    m=len(choices39()['test']);counts=np.zeros((m,5),'d')
    for p,q in zip(a,b,strict=True):
        i=p['product']
        assert (p['product'],p['kind'],p['visible'])==(q['product'],q['kind'],q['visible'])
        use=(scope=='normal'or p['visible']and (scope=='all'or p['kind']==scope or scope=='structure'and p['kind']in ('shift','rotate','replace')))
        if not use:continue
        if scope=='normal':x,y=p['nominal']>=ca,q['nominal']>=cb
        else:x,y=p['strict']and p['altered']>=ca,q['strict']and q['altered']>=cb
        counts[i]+=np.float64([1,x,y,int(x and not y),int(y and not x)])
    rng=np.random.default_rng(392805)
    distribution=counts[rng.integers(0,m,(4000,m))].sum(axis=1)
    distribution=distribution[distribution[:,0]>0]
    lo,hi=np.percentile((distribution[:,2]-distribution[:,1])*100./distribution[:,0],[2.5,97.5])
    n,old,new,loss,gain=counts.sum(0)
    assert new-old==gain-loss and n>0
    return dict(n=int(n),products=int((counts[:,0]>0).sum()),before=int(old),after=int(new),lost=int(loss),gained=int(gain),
                difference_pp=round(float((new-old)*100./n),3),interval_pp=[round(float(lo),3),round(float(hi),3)])
def score39():
    assert read09(VOTE39)==fingerprints39()
    dev=read09(VOTES39/'test.json');selected=dev['selected'];challenger=dev['challenger']
    book=choices39()['test']
    assert len(book)==75 and all(k['role']=='unused'for k in book)
    rows={k:[]for k in dev['operating']}
    for i in range(len(book)):
        h=VOTES39/'test'/('%04d.npz'%i)
        q=load30(h,read09(h.with_suffix('.json'))['hash'])
        tags=truth39('test',i)
        for name,table in rows.items():
            forecasts=branch34(q,name)
            assert forecasts['confidence'].shape==(len(tags['order']),2)and (forecasts['number']<=len(book[i]['part'])).all()
            vals=measure39('test',i,forecasts,tags)
            for row in vals:row['complex']=len(book[i]['part'])>50
            table.extend(vals)
    measured={}
    for name,table in rows.items():
        cut=dev['operating'][name]
        scores=histogram39(table,cut['ordinary'])
        measured[name]=dict(default=scores,conservative=histogram39(table,cut['cautious']),large=histogram39([x for x in table if x['complex']],cut['ordinary']))
        print(name,'fp',scores['total']['fp'],'of',scores['total']['n'],
            [(k,scores[k]['strict'],scores[k]['n'])for k in ('visible','missing','shift','rotate','replace','paint','small','partial')],flush=True)
    intervals={}
    def paired(p,q):
        return {k:paired39(rows[p],rows[q],dev['operating'][p]['ordinary'],dev['operating'][q]['ordinary'],k)
                for k in ['normal','all','structure','missing','shift','rotate','replace','paint']}
    for p,q in [('as35',challenger),('initial',challenger),('ordinary','paired_rank'),('as35',selected)]:
        intervals[p+'-to-'+q]=paired(p,q)
    print('product comparison',intervals['as35-to-'+challenger]['all'],flush=True)
    records=dict(source=sha09(VOTE39),selection=selected,challenger=challenger,reference=dev['reference'],cuts=dev['operating'],
           products=75,counts=measured,deltas=intervals,build=sims38('build',observed39('build')),history=past38(observed39('past')),
           notes='Unseen products in current inventory across manufacturer numbers, canonical layouts and selected inventories. Bootstrap resamples registered products. Historical 31146 photos are repeated, with the same independent textual comparison scope as 38. Course and continuation remain research-only. No mobile promotion or approval.')
    frozen_file(FINAL39,records)
if __name__=='__main__':score39()
