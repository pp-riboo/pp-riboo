"""Hold out untouched product numbers until architecture, weights and all cutoffs are immutable."""
from scopefit11 import *
def setup_control11():
    ctrl=sealed_omr()
    return ctrl['selection'],ctrl['validation'][ctrl['selection']]['threshold'],networks()[1]
def lock_features11():
    return dict(config=experiment11(),files={p:sha09(A/p)for p in ['scopelock11.py','scopegrade11.py']},
        weights={k:sha09(RUN11/k/'run.json')for k in TRIAL11},no_deploy=True,no_tuning_on_test=True)
def lock_scopes11():
    f=FULL/'lock.json'
    if f.is_file():return verify_scope11()
    assert not (FULLD/'test').exists() and not (FULL/'predicted.json').exists()
    q,g,m=load_table11('dev')
    t=truth11(g,m)
    base,stage_cut,old_cut=setup_control11()
    net,h,info=load_evidence(base)
    arms=score11(net,h,q,True)
    del net,h
    dev={}
    for label,method,cut in [
        ('slots10','all10',old_cut),('step_omr10','stage10',stage_cut),
        ('all_omr10','expanded10',stage_cut),('recalibrated_omr10','expanded10',None)]:
        dev[label]=dict(model=method,**development11(arms[method],t,m,fixed=cut))
    for method in TRIAL11:
        net,h,run=get_model11(method)
        pred=score11(net,h,q)['trained']
        for j,sub in enumerate(['dev','conservative']):
            d=development11(pred,t,m,run['config']['budgets'][j])
            before=run['selected'][sub]
            assert abs(d['utility']-before['utility'])<.003
            dev[method+(''if j==0 else '_careful')]=dict(model=method,**before)
        del net,h
    selected=max(TRIAL11,key=lambda k:dev[k]['utility'])
    out=dict(**lock_features11(),policies=dev,selected=selected,original=base,
             notes='All photo decisions are unverified. Early-stage alarms do not grant a whole-build pass.')
    frozen_file(f,out)
    for k,r in dev.items():
        print('dev',k,'both',r['both'],'prev',r['prev'],'current',r['now'],'other',r['other'],'double',r['multi'],'fp',r['false'],flush=True)
    print('locked',selected,sha09(f),flush=True)
    return verify_scope11()
@lru_cache(1)
def verify_scope11():
    fp=FULL/'lock.json'
    meta=read09(fp)
    for k,v in lock_features11().items():assert meta[k]==v
    assert meta['selected']==max(TRIAL11,key=lambda k:meta['policies'][k]['utility'])
    assert all(meta['policies'][k]['false']<=.05*meta['policies'][k]['controls']for k in TRIAL11)
    for key in TRIAL11:
        log=read09(RUN11/key/'run.json')
        assert log['config']==meta['config']and sha09(RUN11/key/log['file'])==log['sha256']
        assert log['selected']['dino_changed']==(56 if key=='dino_tail'else 0)
    return meta
def all_models11(q,which=None):
    info=verify_scope11()
    out={}
    if which is None:
        net,h,parent=load_evidence(info['original'])
        out.update(score11(net,h,q,True))
        del net,h
    for key in TRIAL11:
        if which and key!=which:continue
        net,h,run=get_model11(key)
        out[key]=score11(net,h,q)['trained']
        del net,h
    return out
def make_predictions11():
    cfg=verify_scope11()
    forecasts=all_models11(load_table11('test',False))
    assert {v['model']for v in cfg['policies'].values()}==set(forecasts)
    compact={k:{field:a.tolist()for field,a in result.items()}for k,result in forecasts.items()}
    assert all(len(p['number'])==counts11('test')for p in compact.values())
    file=FULL/'predicted.json'
    frozen_file(file,dict(lock=sha09(FULL/'lock.json'),cases=sha09(FULLD/'test.json'),outputs=compact))
    print('blind predictions',len(compact),counts11('test'),sha09(file),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if '--lock'in sys.argv:lock_scopes11()
    if '--predict'in sys.argv:make_predictions11()
