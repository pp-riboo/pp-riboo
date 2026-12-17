"""Prespecify how an additional training objective can earn promotion in research.
Products, observations and counts stay separate. Only dev labels can choose a model or an operating point.
"""
from regions39 import *
from localize35 import localize35,basic35
from regions35 import region_after35
from draw32 import targets32
from policy34 import cut33
from palette35 import mix35
from collections import defaultdict
EVALUATION39=dict(fraction=.05,folds=4,
  protocol='One operating point from 515 dev clean exposures on both OMR galleries. In each product fold, calibrate on other dev folds only. Count hits at the intended slot AND original visible region AND >=8 color-delta pixels for non-removal changes. Compare this stricter interpretation with ordinary slot and region counts.',
  goal='Cross-product mean of .50 strict top hit, .25 paired hit, .15 pairwise ordering, .10 unthresholded localized. Weight old omission group .35, new removal .13, shift .17, rotation .13, substitution .13 and color .09. Subtract 1.15 times combined false positives. No training from the 75 reserved, historical or user examples.',
  prefer='Candidate must preserve at least the old reference development omission successes minus 5 observations, and add at least .01 to product-held-out merit. Select a diagnostic challenger independently even when ineligible. Require <=7.5% clean alarms on both development libraries and at least two gains in placement/rotation/substitution across validation.')
def legacy39(i):
    q=targets32('dev',i)
    return dict(n=len(q.rows),nominal=q.nominal,covers=q.covers,order=q.order,
           cases=[dict(slot=a['number'],kind='prior',visible=a['pixels'],measurable=a['observable'],equal=a['hidden'],small=a['small'],partial=a['partial'])for a in q.rows])
def truth39(z,i):
    if z=='prior':return legacy39(i)
    assert z in ['dev','test']
    a=answers39(z,i)
    return dict(n=len(a.rows),nominal=a.truth,covers=np.unpackbits(a.cover,axis=2)>0,delta=np.unpackbits(a.delta,axis=2)>0,order=a.order,cases=a.rows)
def measure39(z,i,output,labels):
    assert z in ('prior','dev','test')
    restore=np.argsort(labels['order'])
    assert len(output['confidence'])==len(restore)==2*len(labels['cases'])
    rows=[]
    for j,case in enumerate(labels['cases']):
        a,b=restore[2*j:2*j+2];slot=case['slot']
        mark=(labels['nominal'][j]==slot)&~np.asarray(labels['covers'][j],bool)
        sharper=labels['delta'][j]if 'delta'in labels and case['kind']not in ('missing','occluded')else mark
        loc=output['number'][b]
        x,y=output['x'][b],output['y'][b]
        index=loc==slot;inside=mark[y,x]
        signal=sharper[y,x]
        right=index&inside;precise=right&signal
        score=output['confidence'];normal=float(score[a,0]);change=float(score[b,0])
        exact_same=np.array_equal(output['number'][a],loc)and np.allclose(score[a],score[b],atol=.005,rtol=0)
        rows.append(dict(fold=i%4,source=z,product=int(i),kind=case['kind'],visible=bool(case['measurable']),equal=bool(case['equal']),small=bool(case['small']),
            partial=bool(case['partial']),nominal=normal,altered=change,rank2=float(score[b,1]),
            slot=bool(index[0]),inside=bool(right[0]),strict=bool(precise[0]),second=bool(precise[1]),consistent=bool(exact_same)))
    return rows
def histogram39(items,cut):
    groups=defaultdict(Counter)
    for q in items:
        yes=q['altered']>=cut;ok=q['nominal']<cut;both=yes and q['strict']
        def increment(k):
            groups[k].update(dict(n=1,fp=int(not ok),alert=int(yes),slot=int(yes and q['slot']),inside=int(yes and q['inside']),
                strict=int(both),paired=int(ok and both),ordered=int(q['altered']>q['nominal']),without_cut=int(q['strict']),
                two=int(both or q['second']and q['rank2']>=cut),different=int(not q['consistent'])))
        increment('total')
        increment('clean_old'if q['source']=='prior'else'clean_new')
        if q['equal']:increment('no_signal')
        if not q['visible']:increment('excluded');continue
        increment('visible');increment(q['kind'])
        if q['kind']in ('rotate','replace','shift'):increment('structure')
        if q['small']:increment('small')
        if q['partial']:increment('partial')
    return {k:dict(c)for k,c in groups.items()}
def ordinary39(rows,budget=EVALUATION39['fraction']):
    assert set(a['source']for a in rows)<={'dev','prior'}
    return cut33([v['nominal']for v in rows],budget)
def chosenmetric39(rows):
    assert {q['source']for q in rows}=={'dev','prior'}and len(rows)==515
    common=defaultdict(Counter);points=[]
    for fold in range(EVALUATION39['folds']):
        rest=[r for r in rows if r['fold']!=fold]
        sample=[r for r in rows if r['fold']==fold]
        c=ordinary39(rest)
        points.append(c)
        for k,d in histogram39(sample,c).items():common[k].update(d)
    def success(k):
        a=common[k]
        return (.50*a['strict']+.25*a['paired']+.15*a['ordered']+.10*a['without_cut'])/max(1,a['n'])
    importance={'prior':.35,'missing':.13,'shift':.17,'rotate':.13,'replace':.13,'paint':.09}
    result=sum(w*success(k)for k,w in importance.items())-1.15*common['total']['fp']/common['total']['n']
    threshold=ordinary39(rows)
    return dict(dev=histogram39(rows,threshold),folded={k:dict(v)for k,v in common.items()},cut=threshold,
        cautious=ordinary39(rows,.02),objective=round(result,7),held_out_cuts=points)
def eligible39(base,new):
    v=new['dev']
    return bool(new['objective']>=base['objective']+.01 and
       v['prior']['strict']>=base['dev']['prior']['strict']-5 and v['structure']['strict']>=base['dev']['structure']['strict']+2 and
       all(v[k]['fp']<=.075*v[k]['n']for k in ['clean_new','clean_old']))
def load39():
    # Only development data and prior development exposures. Never instantiate the test loader here.
    bundle=[]
    for z,n in [('dev',len(choices39()['dev'])),('prior',40)]:
        for i in range(n):
            r=region_after35('dev',i,'color')if z=='prior'else fetch39(z,i)
            meta=truth39(z,i)
            assert len(r['lengths'])==len(meta['order'])
            weights=colors35(r)
            bundle.append((z,i,r,meta,weights))
    return bundle
def forward39(net,r,context,method='neighbor'):
    c=localize35(net,r,True,True)
    if method=='aware':return c
    u=localize35(net,r,True,False)
    if method=='neutral':return u
    assert method=='neighbor'
    return mix35(c,u,context)
def metric39(net,collection):
    result=[];digest=hashlib.sha256()
    for z,i,r,labels,context in collection:
        out=forward39(net,r,context)
        pred=basic35(out)
        result.extend(measure39(z,i,pred,labels))
        for k in ['confidence','number','x','y']:digest.update(pred[k].tobytes())
    return dict(**chosenmetric39(result),prediction=digest.hexdigest())
def concise39(report):
    d=report['dev']
    return [report['objective'],round(report['cut'],5),d['clean_old']['fp'],d['clean_new']['fp']]+[d[k]['strict']for k in ('prior','missing','shift','rotate','replace','paint')]
