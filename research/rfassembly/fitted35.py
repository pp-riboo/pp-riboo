"""Collect pose estimates on the training products at the same operating point as the blind inference.
No perturbation based on a held-out example or on a validation or training answer.
"""
from views34 import *
S35=P/'v35'
FIT35=S35/'estimated'
FORM35=FIT35/'design.json'
def plan35():
    assert plans33()==read09(RULE33)
    return dict(source=sha09(PAIRS32/'train.json'),model=sha09(RULE33),aim='Use estimated cameras rather than known cameras for corrective training. Preserve the original uncertainty of alignment on nominal and changed images. Never use pictures from the evaluation products.',
                code=codes24('fitted35 cameras33 pose32 draw32 pilot29 optimize29 fitline30 ribbon30'))
def location35(i):
    assert 0<=i<len(reserve25()['train'])
    return FIT35/('%03d.npz'%i)
def est35(i,model):
    q=location35(i);note=q.with_suffix('.json')
    data=reserve25()['train'][i]
    if not note.is_file():
        rgb=public32('train',i);g=assembly32(data)
        obs=many28(model,rgb)
        initial=guess29(g,obs,CAM32['base'])
        estimate=multilens32(g,rgb,obs,initial)
        payload=dict(**estimate,zoom=obs['zoom'],stable=obs['stable'],box=obs['box'],combined=obs['combined'],wide_score=initial['wide_score'])
        assert len(rgb)==len(payload['rot'])and payload['rot'].shape[1]==12
        digest=save30(q,payload,S35)
        frozen_file(note,dict(method=sha09(FORM35),reference=data['geometry'],images=hashlib.sha256(rgb.tobytes()).hexdigest(),hash=digest))
    info=read09(note)
    assert info['method']==sha09(FORM35)and info['reference']==data['geometry']and info['hash']==sha09(q)
    return sha09(note)
def record35(i):
    q=location35(i);info=read09(q.with_suffix('.json'))
    assert info['method']==sha09(FORM35)and info['reference']==reserve25()['train'][i]['geometry']
    return load30(q,info['hash'])
def create35(a=0,b=None):
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(FORM35,plan35())
    tic=perf_counter();registry={};model=latest28();count=len(reserve25()['train'])
    for i in range(a,count if b is None else b):
        registry[str(i)]=est35(i,model)
        if i==a or (i+1)%8==0:print('collected',i+1,count,'elapsed',int(perf_counter()-tic),'s',flush=True)
    if len(registry)==count:
        frozen_file(FIT35/'train.json',dict(method=sha09(FORM35),records=registry))
    print('completed',len(registry),flush=True)
if __name__=='__main__':create35(*[int(q)for q in sys.argv[1:]])
