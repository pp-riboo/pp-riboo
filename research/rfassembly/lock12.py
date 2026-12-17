"""Freeze per-method decisions before rendering new test products. Produce forecasts without evaluation annotations."""
from learn12 import *
EVAL12=HOME12/'results12.json'
METHOD12={'prior11':'raw','calibrated11':'raw','fine11':'aligned','contour11':'aligned',
    'fine_pixel11':'pixel','pixel11':'pixel','joint':'joint','detail':'detail','detail_careful':'detail','joint_careful':'joint'}
def evidence12():
    cfg=config12()
    return dict(config=cfg,rules=sha09(A/'protocol12.json'),study={p:sha09(A/p)for p in ['lock12.py','grade12.py']},
        runs={k:sha09(HEAD12/k/'run.json')for k in MODES12},source=sha09(HOME12/'development-controls12.json'))
def policies12():
    d=read09(HOME12/'development-controls12.json')['baseline']
    for name in MODES12:
        info=runinfo12(name)['selected']
        for k,field in [(name,'dev'),(name+'_careful','careful')]:
            d[k]=info[field]
    assert set(d)==set(METHOD12)
    return d
@lru_cache(1)
def decision12():
    x=read09(SEAL12)
    assert x['anchor']==evidence12()
    assert x['metrics']==policies12()
    assert x['branch']==METHOD12
    assert x['chosen']==max(MODES12,key=lambda k:x['metrics'][k]['utility'])
    for name,line in x['metrics'].items():
        if name in ('prior11','fine11','fine_pixel11'):continue
        allowed=.02 if name.endswith('_careful')else .05
        assert line['fp']<=allowed*line['normal']and line['neutral_fp']<=allowed*line['neutral_controls']
    return x
def lock12():
    if SEAL12.exists():return decision12()
    assert not (INPUT12/'test').exists() and not PRED12.exists()
    metrics=policies12()
    q,t=data12('dev')
    for mode in MODES12:
        net,h,r=load12(mode)
        p=propose12(net,h,q)
        for name,budget in [(mode,.05),(mode+'_careful',.02)]:
            previous=metrics[name]
            repeated=develop12(p,t,budget,fixed=previous['policy'])
            assert abs(repeated['utility']-previous['utility'])<.003,(previous,repeated)
            assert abs(repeated['both']-previous['both'])<=2
        print('reload',mode,r['selected']['epoch'],r['updates'],metrics[mode],flush=True)
        del net,h
    k=max(MODES12,key=lambda v:metrics[v]['utility'])
    winner=max(['calibrated11','contour11','pixel11']+MODES12,key=lambda v:metrics[v]['utility'])
    frozen_file(SEAL12,dict(anchor=evidence12(),metrics=metrics,branch=METHOD12,chosen=k,dev_winner=winner,
       intended='Both a correct installation ID and a point inside its visible footprint. Secondary diagnosis, multiple defects and synthetic neutral rendering. No production promotion or assembly approval.'))
    print('locked',k,'best overall on dev',winner,sha09(SEAL12),flush=True)
    return decision12()
def all12(base,q):
    # Prior observation and new paired observation carry the identical query image.
    assert torch.equal(base['im'],q['im'])
    cfg=decision12()
    net,old,_=get_model11(cfg['anchor']['config']['model'])
    primary=control12(net,old,base)
    fine,pixel=control12(net,old,q,True)
    del net,old
    raw=dict(raw=primary,aligned=fine,pixel=pixel)
    for mode in MODES12:
        net,h,_=load12(mode)
        raw[mode]=propose12(net,h,q)
        del net,h
    assert set(raw)==set(cfg['branch'].values())
    return raw
def compact12(raw):
    return {k:{p:v.tolist()for p,v in d.items()}for k,d in raw.items()}
def arrays12(raw):
    return {k:{p:np.asarray(v)for p,v in d.items()}for k,d in raw.items()}
def sealed_predictions12():
    x=read09(PRED12)
    z=decision12()
    assert x['model']==sha09(SEAL12) and x['test']==sha09(INPUT12/'test.json')
    assert set(x['outputs'])==set(z['branch'].values())
    return x
def predict12():
    x=decision12()
    if PRED12.exists():return sealed_predictions12()
    # Hold only one large batch at a time, preserving the 30-input RF and 20-input paired batch sizes.
    origin=data12('test',False,prior=True)
    digest=hashlib.sha256(origin['im'].cpu().numpy().tobytes()).hexdigest()
    net,h,_=get_model11(x['anchor']['config']['model'])
    previous=control12(net,h,origin)
    del origin
    torch.cuda.empty_cache()
    q=data12('test',False)
    assert digest==hashlib.sha256(q['im'].cpu().numpy().tobytes()).hexdigest()
    refined,pixel=control12(net,h,q,True)
    del net,h
    predictions=dict(raw=previous,aligned=refined,pixel=pixel)
    for name in MODES12:
        net,h,_=load12(name)
        predictions[name]=propose12(net,h,q)
        del net,h
        print('predicted',name,len(q['im']),flush=True)
    assert set(predictions)==set(x['branch'].values())
    assert all(len(data['number'])==len(groups12()['test'])*2*(len(SCENARIOS)+len(PAIR12)) for data in predictions.values())
    frozen_file(PRED12,dict(model=sha09(SEAL12),test=sha09(INPUT12/'test.json'),images=digest,outputs=compact12(predictions)))
    print('blind seal',len(predictions),sha09(PRED12),flush=True)
    return sealed_predictions12()
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if '--lock'in sys.argv:lock12()
    if '--predict'in sys.argv:predict12()
