"""Hierarchical change assessment with positive evidence for presence at each required installation site."""
from omrevidence10 import *
import random,math,time
FITMODES=['locked_rf','tail_tuned']
def fit_configuration():
    return dict(data=sha09(OBS/'begin.json'),train=sha09(OBS/'train.json'),dev=sha09(OBS/'dev.json'),
        schedule=sha09(A/'omrfit10.py'),architecture=sha09(A/'omrevidence10.py'),parent=lock_small(),
        count=sum(OPT['size'][k]*len(KINDS)*2 for k in ('train','dev')),epochs=6,seed=122801,batch_pairs=10,
        policy='Max branch validation utility only. At most 3 percent pooled false alerts and 5 percent per mode on development. Separate support needs all visible sites to exceed a validation risk bound, never an automatic pass.')
def combine(x,z,p,blend=0.):
    # Foreground-referenced change vs positive support vs blank/ambiguous input.
    base=x['ids']>0
    site=masks_for(x)
    seen=(site*(1-x['surface'][:,9:10].float()/255)).sum((2,3))
    eligible=base&x['valid']&(seen>=.55)&x['usable'][:,None]
    change=torch.logsumexp(z[:,:,2:],2)-torch.logsumexp(z[:,:,:2],2)
    witness=z[:,:,1]-torch.logsumexp(z[:,:,[0,2,3,4]],2)
    w=witness.masked_fill(~eligible,-60.).masked_fill(~base,60.).min(1).values
    total=change*(1.-blend)+blend*x['old'].clamp(-6.,6.)
    s,ix=total.masked_fill(~eligible,-60.).max(1)
    idx=torch.arange(len(s),device='cuda')
    number=x['ids'][idx,ix]
    typ=z[idx,ix,2:].argmax(1)+2
    number=torch.where(s>-55.,number,0)
    mask=site[idx,ix]
    shown=mask*(1-x['surface'][:,9].float()/255.)
    response=.45*x['field'][:,0].float()+1.15*x['field'][:,1].float()+.9*p.clamp(-6,6)+1.85*torch.log(shown.clamp_min(.00001))
    response=response.masked_fill(shown<.03,-100.)
    position=response.flatten(1).argmax(1)
    return dict(score=s,number=number,peak=position,kind=typ,evidence=w)
def policy(a,threshold,support):
    yes=(a['score']>=threshold)&(a['number']>0)
    state=(a['evidence']>=support)&~yes
    return dict(**a,review=yes,positive_evidence=state,retake=~(yes|state))
@torch.no_grad()
def predict(net,head,d,chunk=30):
    net.eval();head.eval()
    preds=[]
    for i in range(0,len(d['im']),chunk):
        out=feed(net,head,batch_select(d,slice(i,i+chunk)),False)
        preds.append(out)
    return [torch.cat(q)for q in zip(*preds)]
def convert(d):
    return {k:v.detach().cpu().numpy()if torch.is_tensor(v)else np.asarray(v)for k,v in d.items()}
def xy_truth(info,peak):
    x=(peak%48)*8+4;y=(peak//48)*8+4
    a=info['truth'][np.arange(len(x))//2,y,x//8]
    return ((a>>(7-x%8))&1).astype(bool)
def develop10(a,labels,meta):
    scores=convert(a);d=convert(labels)
    s=scores['score'];e=scores['evidence']
    edit=d['edited'];mode=meta['mode'];norm=~edit
    thresholds=[]
    for k in ['all',*sorted(set(KINDS))]:
        q=norm if k=='all'else norm&(mode==k)
        neg=np.sort(s[q])
        thresholds.append(float(neg[-1-int(len(neg)*(.03 if k=='all'else .05))])+.0001)
    # A change is actionable only with positive visual evidence, not an all-negative model.
    cut=max(-1.,*thresholds)
    # Require zero support for observed current-step mistakes on this development split only.
    danger=edit&(mode!='prior')
    sup=max(1.,float(np.max(e[danger]))+.0001)
    result=policy(scores,cut,sup)
    alarm=result['review']
    valid=d['has_pixels']&edit
    match=(scores['number']==d['target'])&alarm
    loc=xy_truth(meta,scores['peak'])&match
    notes={}
    for k in sorted(set(KINDS)):
        pos=valid&(mode==k)
        controls=norm&(mode==k)
        notes[k]=dict(n=int(pos.sum()),alarm=int(alarm[pos].sum()),site=int(match[pos].sum()),both=int(loc[pos].sum()),
            controls=int(controls.sum()),fp=int(alarm[controls].sum()),supported=int(result['positive_evidence'][controls].sum()))
    main=valid&np.isin(mode,list(MISSING))
    wrong=valid&np.isin(mode,['shift','pigment'])
    v=(.36*loc[main].mean()+.26*match[main].mean()+.15*loc[wrong].mean()+.13*match[wrong].mean()
        -.72*alarm[norm].mean()+.10*result['positive_evidence'][norm&d['all_visible']].mean())
    return dict(threshold=cut,support=sup,utility=float(v),modes=notes,fp=int(alarm[norm].sum()),present=int(result['positive_evidence'][norm].sum()),
        false_support=int(result['positive_evidence'][danger].sum()),miss_both=int(loc[main].sum()),miss_count=int(main.sum()),
        mismatch_both=int(loc[wrong].sum()),mismatch_count=int(wrong.sum()))
def load_evidence(key):
    assert key in FITMODES
    f=SCORE/key/'run.json'
    info=read09(f)
    assert info['config']==fit_configuration()
    path=f.parent/info['weight']
    assert sha09(path)==info['sha']
    net,head=fresh()
    data=load_file(str(path))
    params={k:v for k,v in data.items()if k.startswith('backbone.')}
    if key=='tail_tuned':
        assert len(params)==82
        assert not net.load_state_dict(params,strict=False).unexpected_keys
    else:assert not params
    head.load_state_dict({k[5:]:v for k,v in data.items()if k.startswith('site.')})
    return net.eval(),head.eval(),info
def train_emphasis(key,x,gt,dev,devgt,devmeta):
    assert key in FITMODES and not (SCORE/'locked.json').exists()
    path=SCORE/key;path.mkdir(parents=True,exist_ok=True)
    if (path/'run.json').is_file():
        load_evidence(key);return
    cfg=fit_configuration()
    seed=cfg['seed']
    net,head=fresh(seed)
    tune=key=='tail_tuned'
    learning=optimizer_groups(net,head,tune);head.estimate(x)
    initial={k:w.detach().cpu().clone()for k,w in net.named_parameters()if w.requires_grad}
    rates=[.00145,2.2e-6,1.35e-5][:len(learning)]
    opt=torch.optim.AdamW([dict(params=params,lr=a)for a,params in zip(rates,learning)],weight_decay=.023)
    pairs=len(x['im'])//2
    size=cfg['batch_pairs']
    per_epoch=math.ceil(pairs/size)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=rates,total_steps=per_epoch*cfg['epochs'],pct_start=.12,div_factor=13.,final_div_factor=48.)
    start=time.perf_counter()
    hist=[];best=None
    print('start OMR',key,pairs,per_epoch,flush=True)
    for epoch in range(1,cfg['epochs']+1):
        torch.manual_seed(seed+13*epoch)
        order=torch.randperm(pairs,device='cuda')
        head.train()
        losses=[]
        for b,pair in enumerate(order.split(size)):
            sel=(pair[:,None]*2+torch.arange(2,device='cuda')[None]).flatten()
            d=batch_select(x,sel);lab=batch_select(gt,sel)
            opt.zero_grad(set_to_none=True)
            output=feed(net,head,d,True)
            loss=objective(d,lab,output)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(learning[0],1.5,error_if_nonfinite=True)
            if tune:torch.nn.utils.clip_grad_norm_(learning[1]+learning[2],.40,error_if_nonfinite=True)
            opt.step();schedule.step()
            losses.append(float(loss.detach()))
            if (b+1)%140==0:print(key,epoch,b+1,'of',per_epoch,round(float(np.mean(losses[-100:])),4),flush=True)
        z,p=predict(net,head,dev)
        assert torch.isfinite(z).all() and torch.isfinite(p).all()
        reports=[]
        for mix in [0.,.2,.4]:
            out=combine(dev,z,p,mix)
            q=develop10(out,devgt,devmeta);q.update(blend=mix)
            reports.append(q)
        choice=max(reports,key=lambda a:a['utility'])
        changed={k:w.detach().cpu().clone().contiguous()for k,w in net.named_parameters()if k in initial and not torch.equal(initial[k],w.detach().cpu())}
        n=sum(k.startswith('backbone.0.encoder.')for k in changed)
        assert n==(56 if tune else 0) and len(changed)==(82 if tune else 0)
        record=dict(epoch=epoch,choice=choice,validation=reports,loss=float(np.mean(losses)),dino_changed=n,all_changed=len(changed))
        hist.append(record)
        print('OMR validation',key,epoch,choice['miss_both'],choice['miss_count'],choice['mismatch_both'],choice['fp'],choice['present'],n,round(time.perf_counter()-start,1),flush=True)
        if best is None or best['choice']['utility']<choice['utility']:
            save={**changed,**{'site.'+k:v.detach().cpu().contiguous()for k,v in head.state_dict().items()}}
            fp=path/f'epoch-{epoch}.safetensors'
            if not fp.exists():save_file(save,str(fp))
            else:
                old=load_file(str(fp))
                assert all(torch.equal(old[k],v)for k,v in save.items())
            best=record
    final=path/f"epoch-{best['epoch']}.safetensors"
    frozen_file(path/'run.json',dict(config=cfg,rates=rates,updates=per_epoch*cfg['epochs'],history=hist,selected=best,
             kind=key,weight=final.name,sha=sha09(final),train_size=len(x['im']),dev_size=len(dev['im'])))
def run_jobs():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    a,b,m=table('train');c,d,f=table('dev')
    print('loaded',len(a['im']),len(c['im']),torch.bincount(b['y'][b['y']>=0].long()).tolist(),flush=True)
    del m
    for key in FITMODES:
        train_emphasis(key,a,b,c,d,f)
        torch.cuda.empty_cache()
if __name__=='__main__':run_jobs()
