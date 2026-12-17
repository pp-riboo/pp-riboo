"""Frozen model comparison and pose-eligibility markers chosen exclusively on development data."""
from fit18 import *
OPTIONS18=S18/'developer.json'
CONFIG18=dict(
  select='Pick the strongest checkpoint by the registered developer objective over both stages. A fitted stage is a candidate only. Static routes, unlearned fit maximum and both learned variants are reported. Real errors are a secondary diagnostic. Never choose a checkpoint on those photos.',
  guard='For a guide pose flag only: on development, aim for at least 90% simultaneous angle and silhouette among marked frames with at least 20 examples. Reject inconsistent nearly tied directions. Never infer installed parts from pose alone. No approval.',
  external='Read images only after final code lock. Labels after full separation. Original and blocked mobile scenes, new OMR pairs, known laboratory pictures. A dual panel gives the two proposed square regions to every pose score and no left/right label. Tests target identification given proposals, not region proposal recall.',
  transfer='Preserve v12 evidence for the error scorer. Use the pose ranker only to select geometry, then use original foreground and original occlusion. Always present v12 baseline.')
def basechoice18():
    return dict(policy=CONFIG18,code=sha09(A/'pick18.py'),runs={k:sha09(FITTED18/k/'run.json')for k in REGIME18},
        weights={k:checked_run18(k)['selected']['sha']for k in REGIME18},teacher=sha09(RAY18/'dev.json'))
def indicator18(pose,scores):
    n,k=scores.shape
    idx=np.arange(n)
    top=scores.argmax(1)
    lead=scores[idx,top]
    r=matrix15(pose[:,:,:3].reshape(-1,3).astype('d')).reshape(n,k,3,3)
    cosine=.5*((r*r[idx,top][:,None]).sum((2,3))-1)
    near=(cosine>np.cos(np.deg2rad(26.)))&(np.linalg.norm(pose[:,:,3:5]-pose[idx,top][:,None,3:5],axis=2)<.18)
    alt=np.where(near,0.,scores).max(1)
    return lead-.18*np.maximum(0.,1.-(lead-alt)/.14)
def cut18(q,p,s):
    order=indicator18(p,s)
    ok=q['yes'][np.arange(len(s)),s.argmax(1)]>0
    rows=[]
    for cut in np.arange(0,1.0001,.01):
        mask=order>=cut
        if mask.sum()<20 or ok[mask].mean()<.90:continue
        rows.append(dict(cut=float(cut),eligible=int(mask.sum()),correct=int(ok[mask].sum()),total=len(mask)))
    return rows[0]if rows else dict(cut=1.01,eligible=0,correct=0,total=len(s))
def choice18():
    z=read09(OPTIONS18)
    assert z['input']==basechoice18()
    assert z['selected']==max(REGIME18,key=lambda k:z['report'][k]['dev']['utility'])
    return z
def pick18():
    assert not LOCK18.exists()
    info=basechoice18();runs={}
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for mode in REGIME18:
        net,head=ranker18(mode)
        dev,y=packed18('dev',net is not None)
        summary,pred=evaluate18(net,head,dev,y)
        assert summary==checked_run18(mode)['selected']['dev']
        gate=cut18(y,dev['pose'].cpu().numpy(),pred)
        runs[mode]=dict(dev=summary,gate=gate,values=hashlib.sha256(pred.tobytes()).hexdigest())
        print(mode,round(summary['utility'],4),gate,flush=True)
        del dev,net,head
        gc.collect();torch.cuda.empty_cache()
    selected=max(REGIME18,key=lambda k:runs[k]['dev']['utility'])
    frozen_file(OPTIONS18,dict(input=info,selected=selected,report=runs))
    print('development leader',choice18()['selected'],flush=True)
@torch.no_grad()
def rank18(fitted,raw,mode):
    core,h=fitted
    joint=mode=='joint'
    data={k:torch.as_tensor(raw[k])for k in ['scene','pose','fit','mask','surface','paint','rgb'if joint else'token']}
    values=[]
    for idx in torch.arange(len(raw['fit'])).split(18):
        select=minibatch18(data,idx,joint)
        z=h(select,image18(core,select))
        values.append(score18(z).cpu().numpy())
    scores=np.concatenate(values)
    assert np.isfinite(scores).all()
    return scores
if __name__=='__main__':pick18()
