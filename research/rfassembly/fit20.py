"""Controlled two-arm GPU comparison. Same initial head, pairs, random stream, loss, updates and test gate."""
from match20 import *
MODES20=('frozen','joint')
RECIPE20=dict(epochs=2,anchors=32,balanced_photos=8,
   rates=[.00085,.000004,.000055],weight_decay=.022,
   selection='Prespecified macro and micro terms on two disjoint development tasks only. Per-arm peak full epoch. No test override. Both arms retained.',
   optimizer='AdamW OneCycleLR with norm clipping, BF16. Both arms start at camera ranker v18 RF-DETR-Seg Small with new identity head from the same seed. No other pretrained classifier. Every input a first anchor once per full epoch, plus real balanced sampling and mates from the same catalogue number.')
def policy20():
    sources={k:sha09(cachefile20(k).with_suffix('.json'))for k in ['train','dev','extra_dev','simulated','query']}
    scripts={k:sha09(A/(k+'.py'))for k in ['shelf20','frames20','turntable20','fit20','match20','distance20']}
    return dict(recipe=RECIPE20,sources=sources,code=scripts,protocol=sha09(SOURCES20),baseline=sha09(FAMILY20/'raw.json'),
            ref={k:sha09(TURN20/(k+'.json'))for k in ['gallery','extension']},initial=checked_run18('joint')['selected']['sha'])
def training_data20():
    pieces=roster20('train')
    result=[];names=[];sources=[]
    for key in ['train','simulated','query']:
        x,c,d=load20(key)
        assert all(k in pieces for k in c)
        result.append(x);names+=c;sources+=d
    n=len(names);assert n==70086 and len(set(names))==256
    data=torch.empty((n,192,192),dtype=torch.uint8,device='cuda')
    i=0
    for q in result:
        for j in range(0,len(q),4096):
            d=np.array(q[j:j+4096],copy=True)
            data[i:i+len(d)].copy_(torch.from_numpy(d));i+=len(d)
    assert i==len(names)
    return data,truth20(names,pieces),sources
def pairs20(y,domains,epoch):
    # Every 80-image batch consists of 32 anchors from a coverage permutation, 8 balanced real anchors,
    # and one independently selected photograph/render of the same design per anchor.
    labels=y.numpy()
    r=np.random.default_rng(SEED20+351*epoch);n=len(labels)
    bs=RECIPE20['anchors'];extra=RECIPE20['balanced_photos']
    target=((n+bs-1)//bs)*bs
    order=r.permutation(n);u=np.resize(order,target).reshape(-1,bs)
    real=np.array([d=='photo'for d in domains]);gen=np.array([d=='generated'for d in domains])
    freq=np.bincount(labels[real],minlength=256).clip(min=1)
    w=real.astype('d')/freq[labels]
    more=r.choice(n,(len(u),extra),p=w/w.sum())
    orig=np.concatenate([u,more],1);seed=orig.reshape(-1)
    mate=np.full(len(seed),-1)
    for k in range(256):
        where=np.flatnonzero(labels[seed]==k)
        assert len(where)>0
        sim=np.flatnonzero((labels==k)&gen);pub=np.flatnonzero((labels==k)&~gen&~real);live=np.flatnonzero((labels==k)&real)
        assert len(sim)==NFIT20
        # Choose a different domain when one exists; do not present duplicate pixels as a second label.
        selected=np.empty(len(where),'i');src=seed[where]
        if len(live):
            alt=r.random(len(src))
            chosen_real=(alt<.53)&~real[src]
            selected[chosen_real]=r.choice(live,int(chosen_real.sum()))
        else:chosen_real=np.zeros(len(src),bool)
        chosen_pub=gen[src]&~chosen_real if len(pub)else np.zeros(len(src),bool)
        if len(pub):selected[chosen_pub]=r.choice(pub,int(chosen_pub.sum()))
        use=~chosen_real&~chosen_pub
        selected[use]=r.choice(sim,int(use.sum()))
        repeat=(src==selected)
        if repeat.any():selected[repeat]=sim[(np.searchsorted(sim,src[repeat])+1)%len(sim)]
        mate[where]=selected
    assert mate.min()>=0 and (seed!=mate).all()and (labels[seed]==labels[mate]).all()
    batch=np.concatenate([orig,mate.reshape(orig.shape)],1)
    assert len(np.unique(batch))==n and (np.sort(u.reshape(-1)[:n])==np.arange(n)).all()
    note=dict(sha=hashlib.sha256(batch.astype('<i4').tobytes()).hexdigest(),steps=len(batch),visits=int(batch.size),
        unique=n,source_counts=dict(Counter(np.array(domains)[batch.ravel()].tolist())),real_vs_other=int((real[seed]^real[mate]).sum()))
    return torch.from_numpy(batch).cuda(),note
def params20(w,h):
    data=OrderedDict(('ident.'+k,v)for k,v in h.named_parameters())
    data.update({k:v for k,v in w.net.named_parameters()if v.requires_grad})
    return data
def start20(mode):
    wrapper,net=reference20()
    params=optimizer_groups(wrapper.net,net,mode=='joint')
    return wrapper,net,params
def state20(w,h):
    d=OrderedDict(('ident.'+k,v.detach().cpu().contiguous().clone())for k,v in h.state_dict().items())
    d.update({k:v.detach().cpu().contiguous().clone()for k,v in w.net.named_parameters()if v.requires_grad})
    return d
def compare20(state,before):
    assert set(state)==set(before)
    stats={}
    for name,a in state.items():
        group=('projection'if name.startswith('backbone.')else 'identity')
        if name.startswith('backbone.0.encoder.'):group='dino'
        if name.endswith(('running_mean','running_var','num_batches_tracked')):group='buffers'
        assert torch.isfinite(a).all()
        d=stats.setdefault(group,dict(total=0,updated=0,parameters=0,l2_squared=0.))
        d['total']+=1;d['updated']+=int(not torch.equal(a,before[name]))
        d['parameters']+=a.numel();d['l2_squared']+=float((a.float()-before[name].float()).square().sum())
    assert all(v['updated']>0 and v['l2_squared']>0 for v in stats.values())
    return stats
def stampweights20(d):
    h=hashlib.sha256()
    for k,v in d.items():h.update(k.encode());h.update(v.numpy().tobytes())
    return h.hexdigest()
def bundle20(mode,epoch=None):
    assert mode in MODES20
    path=FAMILY20/mode
    z=read09(path/'run.json');assert z['protocol']==policy20()and z['stage']==mode
    assert z['selected']==max(z['rounds'],key=lambda q:q['dev']['selection'])
    out=z['selected']if epoch is None else z['rounds'][epoch-1]
    assert sha09(path/out['file'])==out['sha']
    return out
def loadidentity20(mode,epoch=None):
    if mode=='raw':return reference20(True)
    rec=bundle20(mode,epoch)
    wrapper,head,_=start20(mode)
    delta=load_file(str(FAMILY20/mode/rec['file']))
    classifier={k[6:]:v for k,v in delta.items()if k.startswith('ident.')}
    head.load_state_dict(classifier,strict=True)
    trunk={k:v for k,v in delta.items()if k.startswith('backbone.')}
    if mode=='joint':
        assert len(trunk)==82
        assert not wrapper.net.load_state_dict(trunk,strict=False).unexpected_keys
    else:assert not trunk
    return wrapper,head.eval()
def train20(mode):
    assert mode in MODES20 and not FREEZE20.exists()
    init20()
    path=FAMILY20/mode;path.mkdir(exist_ok=True,parents=True)
    if (path/'run.json').is_file():return bundle20(mode)
    policy=policy20();frozen_file(FAMILY20/'policy.json',policy)
    wrapper,head,groups=start20(mode);initial=state20(wrapper,head)
    first=stampweights20({k:v for k,v in initial.items()if k.startswith('ident.')})
    rates=RECIPE20['rates'][:len(groups)];epochs=RECIPE20['epochs']
    optim=torch.optim.AdamW([dict(params=group,lr=lr)for group,lr in zip(groups,rates,strict=True)],weight_decay=RECIPE20['weight_decay'])
    data,y,labels=training_data20();dev=devset20()
    schedule=[pairs20(y,labels,ep+1)for ep in range(epochs)]
    length=sum(len(t[0])for t in schedule)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optim,rates,total_steps=length,pct_start=.12,final_div_factor=50)
    y=y.cuda();physics=dimensions20()
    holder=list(params20(wrapper,head).values())
    log=[];count=0
    print('training',mode,len(data),length,'parameters',[sum(q.numel()for q in p)for p in groups],flush=True)
    tic=time.perf_counter()
    for ep,(batches,manifest)in enumerate(schedule,1):
        torch.manual_seed(SEED20+814*ep)
        head.train();wrapper.net.eval()
        total=torch.zeros(5,device='cuda')
        for j,indices in enumerate(batches,1):
            optim.zero_grad(set_to_none=True)
            batch=data.index_select(0,indices)
            pred=head(wrapper(input20(batch,True)))
            loss,stats=loss20(pred,y[indices],physics)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(holder,1.5,error_if_nonfinite=True)
            optim.step();scheduler.step();count+=1
            total+=stats
            if j%240==0 or j==1:
                print(mode,ep,j,'of',len(batches),'loss,accuracy',*[round(x,4)for x in (total[[0,4]]/j).tolist()],'seconds',round(time.perf_counter()-tic,1),flush=True)
        report=grade_dev20(wrapper,head,dev)
        state=state20(wrapper,head);changed=compare20(state,initial)
        dest=path/f'epoch-{ep}.safetensors'
        if dest.exists():
            previous=load_file(str(dest))
            assert all(torch.equal(previous[k],z)for k,z in state.items())and set(previous)==set(state)
        else:save_file(state,str(dest))
        rec=dict(epoch=ep,total_steps=count,summary=(total/len(batches)).tolist(),dev=report,inputs=manifest,
            file=dest.name,sha=sha09(dest),changed=changed)
        frozen_file(dest.with_suffix('.json'),rec);log.append(rec)
        print('development',mode,ep,line20(report),round(time.perf_counter()-tic,1),flush=True)
    assert count==length
    best=max(log,key=lambda q:q['dev']['selection'])
    frozen_file(path/'run.json',dict(protocol=policy,init=first,stage=mode,rounds=log,total_updates=count,selected=best))
    return bundle20(mode)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        print('complete',mode,train20(mode)['epoch'],flush=True)
        gc.collect();torch.cuda.empty_cache()
