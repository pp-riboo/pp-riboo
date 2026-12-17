"""Actual GPU fit of a relative view scorer, then a matched fine-tune of the RF-DETR DINOv2 tail."""
from relative18 import *
import gc
REGIME18={
    'adaptor':dict(batch=24,epochs=10,lr=[.0015]),
    'joint':dict(batch=16,epochs=5,lr=[.00045,.0000017,.000012])}
def training18():
    return dict(optimizer='AdamW with OneCycleLR and clipped gradients, relative ranking, absolute quality and verification summaries',
           plan=REGIME18,seed=SEED18,features=modelspec18(),
           data={k:[sha09(p/(k+'.json'))for p in [CAMP18,TEACH18,RAY18]]for k in ('train','dev')},
           source={f:sha09(A/(f+'.py'))for f in ['fit18','relative18','sensor18','targets18','omrevidence10']},
           claim='The pose scorer sees rendered geometry, camera proposals and photographed RGB evidence only. Joint fine-tuning updates internal DINOv2 blocks 9 through 11, layer normalization, and RF backbone projection. The original proposal extractors and the v12 downstream error weights stay frozen.')
def packed18(split,joint):
    s=teacher_stack18(split)
    cfg=read09(TEACH18/(split+'.json'))
    n=cfg['rows']
    numeric=[];shelf={};offset=0
    # Bounded allocation, keep either compressed observations or existing tokens, never both for training.
    place='cuda' if torch.cuda.mem_get_info()[0]>(4200000000+1150000*n)else 'cpu'
    for i in range(len(entities15(split))):
        p=content18(split,i)
        t=teacher18(split,i)
        assert s['labels'][i]==sha09(scorepath18(split,i).with_suffix('.json'))
        count=len(p['fit'])
        keep=['scene','pose','fit','mask','surface','paint','rgb'if joint else'token']
        if not shelf:
            for k in keep:
                a=p[k];shelf[k]=torch.empty((n,*a.shape[1:]),device=place,dtype=torch.from_numpy(a).dtype)
        for k in keep:shelf[k][offset:offset+count].copy_(torch.from_numpy(p[k]))
        numeric.append(t);offset+=count
    assert n==offset
    return shelf,joined18(numeric)
def minibatch18(data,idx,joint):
    if data['scene'].device.type=='cpu':return select18(data,idx.cpu(),joint)
    return {k:v.index_select(0,idx)for k,v in data.items()}
def keyed18(net,head):
    weights={'relative.'+k:v for k,v in head.named_parameters()}
    if net is not None:weights.update({k:v for k,v in net.named_parameters()if v.requires_grad})
    return weights
def checked_run18(mode):
    p=FITTED18/mode/'run.json'
    r=read09(p)
    assert r['definition']==training18()and r['id']==mode
    assert r['parent']==(sha09(SEAL12)if mode=='adaptor'else sha09(FITTED18/'adaptor'/'run.json'))
    assert r['selected']==max(r['history'],key=lambda t:t['dev']['utility'])
    assert sha09(p.parent/r['selected']['file'])==r['selected']['sha']
    return r
def ranker18(mode):
    assert mode in REGIME18
    record=checked_run18(mode)['selected']
    net=load12('joint')[0]if mode=='joint'else None
    head=Rank18().cuda()
    z=load_file(str(FITTED18/mode/record['file']))
    head.load_state_dict({k[len('relative.'):]:v for k,v in z.items()if k.startswith('relative.')},strict=True)
    if net is not None:
        trunk={k:v for k,v in z.items()if k.startswith('backbone.')}
        assert len(trunk)==82 and not net.load_state_dict(trunk,strict=False).unexpected_keys
        net.requires_grad_(False).eval()
    return net,head.eval()
def snapshot18(net,head,initial,path):
    trainable=keyed18(net,head)
    assert set(trainable)==set(initial)
    weights={k:v.detach().cpu().contiguous().clone()for k,v in trainable.items()}
    measures={}
    for k,w in weights.items():
        label='dino'if k.startswith('backbone.0.encoder.')else'projection'if k.startswith('backbone.')else'rank'
        sub=measures.setdefault(label,dict(weights=0,tensors=0,changed=0,squared_norm=0.))
        assert torch.isfinite(w).all()
        sub['weights']+=w.numel();sub['tensors']+=1
        sub['changed']+=int(not torch.equal(initial[k],w))
        sub['squared_norm']+=float((initial[k]-w).square().sum())
    assert all(q['tensors']==q['changed']and q['squared_norm']>0 for q in measures.values())
    assert measures['rank']['weights']==200588 and measures['rank']['changed']==37
    if net is not None:
        assert measures['dino']['tensors']==56 and measures['projection']['tensors']==26
    if path.is_file():
        prior=load_file(str(path))
        assert set(weights)==set(prior)
        for k,z in prior.items():torch.testing.assert_close(weights[k],z,rtol=.00001,atol=.000001)
    else:save_file(weights,str(path))
    return dict(file=path.name,sha=sha09(path),changes=measures)
@torch.no_grad()
def evaluate18(net,head,dev,label):
    head.eval();res=[]
    for ix in torch.arange(len(label['yes']),device='cuda').split(18):
        values=minibatch18(dev,ix,net is not None)
        output=head(values,image18(net,values))
        res.append(score18(output))
    output=torch.cat(res).cpu().numpy()
    assert output.shape==label['yes'].shape and np.isfinite(output).all()
    return report18(label,output.argmax(1)),output
def run18(mode):
    assert not LOCK18.exists()
    path=FITTED18/mode;path.mkdir(exist_ok=True,parents=True)
    if (path/'run.json').exists():return checked_run18(mode)
    cfg=training18()
    frozen_file(FITTED18/'plan.json',cfg)
    joint=mode=='joint'
    origin=sha09(SEAL12)if not joint else sha09(FITTED18/'adaptor'/'run.json')
    torch.manual_seed(SEED18)
    if joint:
        net=load12('joint')[0].eval()
        _,model=ranker18('adaptor')
        params=optimizer_groups(net,model,True)
    else:net=None;model=Rank18().cuda();params=[list(model.parameters())]
    tr,y=packed18('train',joint)
    dev,t=packed18('dev',joint)
    actual={k:torch.as_tensor(y[k],device='cuda')for k in ['yes','iou','value','angle']}
    initial={k:x.detach().cpu().clone()for k,x in keyed18(net,model).items()}
    spec=REGIME18[mode];n=len(y['yes']);bs=spec['batch'];length=(n+bs-1)//bs
    assert (n,len(t['yes']))==(5349,880)
    opt=torch.optim.AdamW([dict(params=a,lr=r)for a,r in zip(params,spec['lr'],strict=True)],weight_decay=.025)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,spec['lr'],epochs=spec['epochs'],steps_per_epoch=length,pct_start=.126,div_factor=10.,final_div_factor=38.)
    history=[];step=0;tic=perf_counter()
    print('pose-ranking',mode,n,length*spec['epochs'],[sum(w.numel()for w in v)for v in params],flush=True)
    for epoch in range(1,spec['epochs']+1):
        model.train()
        if net is not None:net.eval()
        torch.manual_seed(SEED18+epoch*83+610*int(joint))
        order=torch.randperm(n,device='cuda')
        total=0.
        for j,x in enumerate(order.split(bs)):
            d=minibatch18(tr,x,joint)
            goal={k:v[x]for k,v in actual.items()}
            opt.zero_grad(set_to_none=True)
            scores=model(d,image18(net,d))
            loss=cost18(scores,goal)
            loss.backward()
            nn.utils.clip_grad_norm_(params[0],1.4,error_if_nonfinite=True)
            if joint:nn.utils.clip_grad_norm_(params[1]+params[2],.33,error_if_nonfinite=True)
            opt.step();scheduler.step();step+=1;total+=loss.detach()
            if j and j%150==0:print('updates',mode,step,'sec',round(perf_counter()-tic,1),flush=True)
        res,raw=evaluate18(net,model,dev,t)
        entry=snapshot18(net,model,initial,path/f'pass-{epoch:02}.safetensors')
        rec=dict(epoch=epoch,updates=step,cost=float(total/length),dev=res,**entry)
        history.append(rec);metrics=res['metrics']
        print('dev',mode,epoch,round(rec['cost'],4),round(res['utility'],4),*[metrics[z]['selected']for z in ('photo','phone_cover','paint','neutral')],round(perf_counter()-tic,1),flush=True)
    assert step==spec['epochs']*length
    frozen_file(path/'run.json',dict(definition=cfg,id=mode,history=history,selected=max(history,key=lambda z:z['dev']['utility']),parent=origin,updates=step))
    return checked_run18(mode)
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for mode in sys.argv[1:]:
        info=run18(mode)
        print('finished',mode,info['selected']['epoch'],info['selected']['dev']['utility'],flush=True)
        gc.collect();torch.cuda.empty_cache()
