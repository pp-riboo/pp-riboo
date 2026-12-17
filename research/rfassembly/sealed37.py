"""Blind manual search outputs are locked before opening any step annotations.
Recognition of a visible step is defined only on normal photographs.
"""
from query37 import *
PUB37=S37/'sim-score'
AGG37=S37/'comparison.json'
EVAL37=dict(label='Compare first three and first nine, single best step, and the fixed development margin for the best vs runner-up. Include all steps, including loose modules. Score clean visible states only. For past real photographs, pre-existing unique visible step only for exact credit. Multi-step alternatives in a separate set. Intended step on an error does not necessarily equal visible step.',
      recheck='For each simulated sequence only, pre-select first two clean looks at the same stage as a two-input comparison. Do not pair based on prediction outcome. Do not choose the better of two individual answers using labels. Average top-nine truncated scores relative to the best, with 0.12 cap per disagreement. No automatic approval.')
def archive37(z):
    if z!='control':
        assert z=='build'
        readchoice37()
    streams=streams37(scanbook37(z),readrank37(z),fitted37(z),readchanges37(z))
    values=store37(streams)
    # No group IDs or normal/abnormal membership are included in these predictions.
    for k,v in streams.items():
        order=values[k+'_order']
        delta=np.take_along_axis(v,order,axis=1)-values[k+'_top'][:,None]
        values[k+'_delta']=np.maximum(delta,-.12)
    return values
def fingerprint37():
    assert read09(MOTION37)==option37()
    return dict(script=codes24('query37 sealed37 choose37 neighbors37'),methods=sha09(LOCK37),contract=EVAL37,
          files={z:sha09(DIFF37/(z+'.json'))for z in ['control','build']},past=sha09(OUTPUT37))
def submit37():
    past=predictions37()
    digests={}
    for z in ['control','build']:
        packed=archive37(z)
        for k in PLANS37:
            order=packed[k+'_order'];gap=packed[k+'_gap']
            n=read09(SIM37/(z+'.json'))['images']
            assert order.shape==(n,9)and gap.shape==(n,)and np.isfinite(gap).all()
            assert not (np.diff(np.sort(order,axis=1))==0).any()
            assert past[k+'_order'].shape==(145,9)
        digests[z]=save30(PUB37/(z+'.npz'),packed,S37)
    frozen_file(ANSWERS37,dict(settings=fingerprint37(),predictions=digests))
    print('search predictions fixed',flush=True)
def table37(z):
    entry=read09(ANSWERS37)
    assert entry['settings']==fingerprint37()
    if z=='past':return predictions37()
    return load30(PUB37/(z+'.npz'),entry['predictions'][z])
def ranks37(index,keys,guess,top,margin):
    # Each row contains one or more independently declared plausible stages.
    queries=np.atleast_1d(np.int32(index))
    assert len(keys)==len(queries)and all(len(k)>0 for k in keys)
    ordered=guess[top+'_order'][queries];gap=guess[top+'_gap'][queries]
    ranks=np.int32([next((j for j,x in enumerate(vec,1)if x in valid),999)for vec,valid in zip(ordered,keys,strict=True)])
    entry=dict(n=len(ranks),first=int(np.sum(ranks==1)),three=int(np.sum(ranks<=3)),nine=int(np.sum(ranks<=9)))
    if margin is not None:
        keep=gap>margin
        entry.update(offered=int(keep.sum()),wrong=int((keep&(ranks!=1)).sum()))
    return entry
def overview37(index,keys,guess):
    main,gap=readchoice37()
    return {k:ranks37(index,keys,guess,k,gap if k==main else None)for k in ['geometry','color',*PLANS37]}
def pairscore37(order,delta,count):
    n=len(order)
    table=np.full((n,count),-.12,'d')
    table[np.arange(n)[:,None],order]=np.maximum(-.12,delta)
    return np.argsort(-table.mean(0),kind='stable')
def double37(z,known,forecast):
    seq=book37(z);mode,gap=readchoice37()
    hit=[0]*3;pairs=0;single=[0,0];multiple=0
    for j,stage in enumerate(seq):
        ids=[n for n,(row,_)in enumerate(known)if row['stage']==stage and not row['changed']and row['photo'] in (0,1)]
        ids.sort(key=lambda i:known[i][0]['photo'])
        assert len(ids)==2 and len(set(known[i][0]['photo']for i in ids))==2
        order=forecast[mode+'_order'][ids];delta=forecast[mode+'_delta'][ids]
        final=pairscore37(order,delta,len(seq))
        for v in range(2):single[v]+=int(j==order[v,0])
        for v,k in enumerate([1,3,9]):hit[v]+=int(j in final[:k])
        multiple+=int(order[0,0]!=order[1,0])
        pairs+=1
    return dict(pairs=pairs,single=single,first=hit[0],three=hit[1],nine=hit[2],disagree=multiple)
def report_sim37(z):
    q=table37(z)
    bank=bank37(z,True)
    ids=[i for i,(row,_)in enumerate(bank)if not row['changed']]
    seq=book37(z)
    chosen,gap=readchoice37()
    def bundle(x):return overview37(x,[[seq.index(bank[i][0]['stage'])]for i in x],q)
    full=bundle(ids)
    assert full[chosen]['n']==len(seq)*POSITIONS37[z]
    comp={kind:bundle([i for i in ids if bank[i][0]['stage'].startswith(kind)])[chosen]for kind in sorted({k.split('-')[0]for k in seq})}
    positions=[bundle([i for i in ids if bank[i][0]['photo']==j])[chosen]for j in range(POSITIONS37[z])]
    wrong=[i for i in ids if bank[i][0]['stage']!=seq[q[chosen+'_order'][i,0]]]
    nearby=0;module=0
    for i in wrong:
        actual=bank[i][0]['stage'];proposed=seq[q[chosen+'_order'][i,0]]
        if actual.split('-')[0]!=proposed.split('-')[0]:module+=1
        elif abs(int(actual.split('-')[1])-int(proposed.split('-')[1]))<=2:nearby+=1
    second=double37(z,bank,q)
    print(z,[(k,r['first'],r['three'],r['nine'])for k,r in full.items()],flush=True)
    print('chosen',full[chosen],comp,positions,'pairs',second,flush=True)
    return dict(results=full,components=comp,camera=positions,errors=dict(all=len(wrong),within_two=nearby,manual=module),pair=second)
def release37():
    controls=report_sim37('control')
    key,cut=readchoice37()
    orig=read09(LOCK37)['results'][key]
    assert all(orig[k]==controls['results'][key][k]for k in ['n','first','three','nine','offered'])
    build=report_sim37('build')
    frozen_file(AGG37,dict(preregistration=sha09(ANSWERS37),development=controls,simulated=build,primary=key,screen=cut))
if __name__=='__main__':
    for y in sys.argv[1:]:
        if y=='seal':submit37()
        elif y=='report':release37()
        else:raise ValueError('unknown operation')
