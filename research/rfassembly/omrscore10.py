"""Seal the whole study before generating audit observations. Predict without opening answer arrays."""
from omrfit10 import *
def identity():
    hashes={}
    result={}
    for model in FITMODES:
        path=SCORE/model/'run.json';log=read09(path)
        assert log['config']==fit_configuration()
        assert sha09(path.parent/log['weight'])==log['sha']
        assert log['selected']['dino_changed']==(56 if model=='tail_tuned'else 0)
        hashes[model]=[sha09(path),log['sha']]
        result[model]=log['selected']['choice']
    return dict(runs=hashes,validation=result,selection=max(FITMODES,key=lambda k:result[k]['utility']),
        protocol=fit_configuration(),method=sha09(A/'omrscore10.py'),score=sha09(A/'omrgrade10.py'),
        controls=['full10','stage10'],app_approved=False,raw_user_photos=False)
@lru_cache(1)
def sealed_omr():
    path=SCORE/'locked.json'
    assert path.exists()
    info=read09(path)
    assert info==identity()
    assert check_condition()==read09(OBS/'begin.json')
    return info
def commit():
    if (SCORE/'locked.json').exists():return sealed_omr()
    assert not (OBS/'test').exists() and not (SCORE/'predictions.json').exists()
    # Validate reproducibility of the stored weight + threshold combination without any test label.
    c,g,m=table('dev')
    for key in FITMODES:
        net,head,details=load_evidence(key)
        z,p=predict(net,head,c)
        pick=details['selected']['choice']
        out=combine(c,z,p,pick['blend'])
        again=develop10(out,g,m)
        assert abs(pick['utility']-again['utility'])<=.003
        print('reviewed',key,'both',again['miss_both'],'mixed',again['mismatch_both'],'fp',again['fp'],
              'supported',again['present'],'unsafe',again['false_support'],flush=True)
        del net,head,z,p
    frozen_file(SCORE/'locked.json',identity())
    print('OMR selected',sealed_omr()['selection'],sha09(SCORE/'locked.json'),flush=True)
def previous(fields,eligible=True):
    atoms={}
    for k in ('full10','stage10'):
        atoms[k]={f:np.concatenate([np.asarray(row[k][f])for row in fields])for f in fields[0][k]}
        p=atoms[k];p['number']=p['instance']
        p['positive_evidence']=np.zeros(len(p['number']),bool)
        p['kind']=np.full(len(p['number']),2,dtype=int)
    return atoms
def legacy(fields):
    return {key:{k:t.tolist()for k,t in value.items()}for key,value in previous(fields).items()}
def localized(net,head,q,rule):
    z,p=predict(net,head,q)
    values=combine(q,z,p,rule['blend'])
    result=policy(values,rule['threshold'],rule['support'])
    assert not torch.any(result['positive_evidence']&result['review'])
    return {k:v.cpu().tolist()for k,v in result.items()}
def trial():
    cfg=sealed_omr()
    result=table('test',False)
    baselines=[read09(OBS/'test'/f'{i:03}.json')['baseline']for i in range(len(manifest('test')))]
    reports=legacy(baselines)
    for k in FITMODES:
        net,head,log=load_evidence(k)
        reports[k]=localized(net,head,result,cfg['validation'][k])
        del net,head
    assert all(len(d['review'])==OPT['size']['test']*len(KINDS)*2 for d in reports.values())
    frozen_file(SCORE/'predictions.json',dict(lock=sha09(SCORE/'locked.json'),inputs=sha09(OBS/'test.json'),reports=reports))
    print('OMR sealed predictions',len(result['ids']),sha09(SCORE/'predictions.json'),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    if '--lock' in sys.argv:commit()
    if '--predict'in sys.argv:trial()
