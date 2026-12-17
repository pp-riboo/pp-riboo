"""Replay registered v12/v18 inference directly on the same shuffled photographs of generated products."""
from policy34 import *
import defects18 as prior
OLD34=S34/'baseline'
OLDLEDGER34=OLD34/'estimated.json'
LABELS34=S32/'held-out-predictions.json'
def prior_rule34():
    assert prior.sealed18()['winner']=='joint'
    return dict(code=codes24('old34 defects18 register18 real12 candidates18'),model=sha09(prior.LOCK18),controls=sha09(SELECT34),
        thresholds={k:prior.decision12()['metrics'][k]['policy']for k in ('joint','joint_careful')},
        source=sha09(PAIRS32/'next.json'))
def replay34():
    confirm34()
    seed25(SEED29);torch.set_num_threads(2);cv2.setNumThreads(1)
    config=OLD34/'config.json'
    frozen_file(config,prior_rule34())
    logged={};start=perf_counter()
    engine=prior.init_inspection18('joint')
    for i,row in enumerate(reserve25()['next']):
        file=OLD34/('%03d.npz'%i);meta=file.with_suffix('.json')
        images=public32('next',i)
        signature=hashlib.sha256(images.tobytes()).hexdigest()
        if not meta.exists():
            geo=prior.handed11(prior.mesh_of(row['part'],row['geometry']))
            output=prior.inspect18(engine,'joint','comparison-34-'+str(i),geo,row['part'],row['add'],images,True)
            state={k+'__'+field:a for k in ('v12','v18')for field,a in prior.objects16(output,k).items()}
            h=save30(file,state,S34)
            frozen_file(meta,dict(input=signature,payload=h,config=sha09(config)))
        d=read09(meta)
        assert d['config']==sha09(config)and d['payload']==sha09(file)and d['input']==signature
        logged[str(i)]=sha09(meta)
        if not i or (i+1)%6==0:print('baselines',i+1,len(lesson34('next')),int(perf_counter()-start),'s',flush=True)
    frozen_file(OLDLEDGER34,dict(protocol=sha09(config),items=logged))
def legacy34(i,prefix):
    p=OLD34/('%03d.npz'%i);f=p.with_suffix('.json')
    assert read09(OLDLEDGER34)['items'][str(i)]==sha09(f)
    q=prior.objects16(load30(p,read09(f)['payload']),prefix)
    q['confidence']=np.where(q['number']>0,q['confidence'],-1.e6)
    return q
def seal_forecasts34():
    confirm34()
    assert read09(OLD34/'config.json')==prior_rule34()
    for i in lesson34('next'):
        v=legacy34(i,'v18')
        for mode in ('plain','color'):
            p=load_estimate34('next',i,mode)
            assert p['first__number'].shape==v['number'].shape==(2*COUNT32['next'],2)
            assert read09(folders34('next',i,mode).with_suffix('.json'))['images']==read09(OLD34/('%03d.json'%i))['input']
    frozen_file(LABELS34,dict(presets=sha09(HOLD34),current=sha09(SCORES34/'next.json'),prior=sha09(OLDLEDGER34),
       unseen=sha09(PAIRS32/'next.json'),script=sha09(A/'old34.py')))
    print('recorded and hashed before label scoring',flush=True)
if __name__=='__main__':
    for item in sys.argv[1:]:
        if item=='forecast':replay34()
        elif item=='seal':seal_forecasts34()
        else:raise ValueError('unknown phase')
