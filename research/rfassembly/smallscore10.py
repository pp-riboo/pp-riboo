"""Make one decision per synthetic RGB. Test projections stay offline until both forecasts are sealed."""
from smallfit10 import *
from decision09 import sealed9
from layercase09 import frozen_layer
from functools import lru_cache
def calibrate_budgets():
    assert not (U/'model-lock.json').exists()
    d=samples_fit('dev');opts=read09(U/'options.json')
    previous=d['prev'].masked_fill(~d['ok'],-32.)
    best=opts['selected']
    revised=score_slots(d,open_net(best['files']),best['weight'])
    val=revised.max(1).values
    val=torch.where(d['usable'],val,-100.).cpu().numpy()
    y=d['label'].cpu().numpy()
    threshold=-30.
    for m,count in opts['baseline']['summary'].items():
        norm=np.sort(val[(d['mode']==m)&~y])
        threshold=max(threshold,float(norm[-count['fp']-1])+.0001)
    control=dict(layers09_budget=develop(d,previous),slots10_conservative=develop(d,revised,threshold))
    frozen_file(U/'comparison.json',control)
    print('dev shared budgets',[(k,round(v['threshold'],5),[(m,s['exact'],s['fp'])for m,s in v['summary'].items()])for k,v in control.items()],flush=True)
@lru_cache(1)
def lock_small():
    sealed9();frozen_layer()
    plan=read09(U/'options.json')
    assert plan['hash']==sha09(A/'smallfit10.py')
    code=['connected10.py','render10.py','smallplan10.json','smallfit10.py','smallscore10.py','smallgrade10.py']
    files=['groups.json','train-data.json','dev-data.json','options.json','comparison.json']+plan['selected']['files']
    h=U/'model-lock.json'
    if not h.exists():
        for split in ['test','replay']:
            assert not (U/(split+'-data.json')).exists()
    payload=dict(code={f:sha09(A/f) for f in code},files={f:sha09(U/f)for f in files},
        sensor=sha09(P/'v09'/'sealed.json'),layer=sha09(L9/'locked.json'),deployed=False)
    frozen_file(h,payload)
    return sha09(h)

@lru_cache(1)
def networks():
    lock_small()
    cfg=read09(U/'options.json')['selected']
    return open_net(cfg['files']),cfg['threshold'],cfg['weight']

@torch.no_grad()
def decision(d,a,scores,threshold):
    val,idx=scores.max(1)
    ix=torch.where(val>-19,idx+1,0)
    ids=gpu(a['ids'])
    atlas=F.avg_pool2d(((ids==ix[:,None,None])&(ids>0)).float()[:,None],2)[:,0]
    cover=gpu(a['heat_input'][:,16]).float()
    h=gpu(a['z']).float()+1.7*gpu(a['gain']).float()+1.7*torch.log((atlas*(1.-cover)).clamp_min(.0001))
    point=h.flatten(1).argmax(1)
    review=d['usable']&(val>=threshold)&(ix>0)
    ambiguous=(d['flag']!=0)&~review
    raw=dict(review=review,retake=(~d['usable'])|ambiguous,peak=point,instance=ix,margin=val-threshold)
    return {k:z.cpu().tolist()for k,z in raw.items()}

@torch.no_grad()
def decisions(a):
    nets,t,w=networks()
    d=slots(a)
    old=decision(d,a,d['prev'],float(a['cut']))
    revised=score_slots(d,nets,w)
    ctrl=read09(U/'comparison.json')
    return dict(layers09=old,slots10=decision(d,a,revised,t),
        layers09_budget=decision(d,a,d['prev'],ctrl['layers09_budget']['threshold']),
        slots10_conservative=decision(d,a,revised,ctrl['slots10_conservative']['threshold']))
def predict_set(split):
    assert split in ('test','replay')
    expected=key_list(split)
    records=[]
    for key,i,sha,n in recs10(split):
        assert key==expected[i]
        with sample10(split,i)as a:
            p=decisions(a)
            assert len(p['slots10']['review'])==n
            records.append(dict(rgb=str(a['rgb_digest']),prediction=p))
    saved=dict(lock=lock_small(),observation=sha09(U/(split+'-data.json')),raw=records)
    dest=U/(split+'-scored.json')
    frozen_file(dest,saved)
    print(split,'decisions sealed',len(records),sha09(dest),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    if not (U/'comparison.json').exists():calibrate_budgets()
    print('selected',lock_small(),flush=True)
    for name in sys.argv[1:]:predict_set(name)
