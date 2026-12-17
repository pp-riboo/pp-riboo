"""Continue v11 in two stages. Store only changed neural tensors. A later stage cannot replace an earlier one just by being newer."""
from outcome12 import *
import gc
from time import perf_counter
MODES12=['detail','joint']
def config12():
    assert read09(INPUT12/'basis.json')==dependency12()
    ctrl=read09(HOME12/'development-controls12.json')
    assert ctrl['script']==sha09(A/'outcome12.py')and ctrl['dev']==sha09(INPUT12/'dev.json')
    return dict(dataset=sha09(INPUT12/'basis.json'),train=sha09(INPUT12/'train.json'),dev=sha09(INPUT12/'dev.json'),
      controls=sha09(HOME12/'development-controls12.json'),sources={k:sha09(A/k)for k in ['paired12.py','outcome12.py','learn12.py']},
      parent=sha09(FULL/'lock.json'),model=verify_scope11()['selected'],seed=PLAN12['seed'],products=len(groups12()['train']),
      stages={'detail':dict(epochs=3,lr=[.00135]),'joint':dict(epochs=3,lr=[.00038,.000084,1.1e-6,8.e-6])},
      products_per_block=12,pairs=12,development_only_selection=True,approval=False)
def runinfo12(mode):
    cfg=config12()
    folder=HEAD12/mode
    info=read09(folder/'run.json')
    assert info['config']==cfg and info['name']==mode
    assert info['parent']==(cfg['parent']if mode=='detail'else sha09(HEAD12/'detail'/'run.json'))
    assert info['selected']==max(info['history'],key=lambda r:r['dev']['utility'])
    assert sha09(folder/info['selected']['file'])==info['selected']['sha']
    return info
def load12(mode,epoch=None):
    assert mode in MODES12
    info=runinfo12(mode)
    selected=info['selected']if epoch is None else info['history'][epoch-1]
    path=HEAD12/mode/selected['file']
    assert sha09(path)==selected['sha']
    delta=load_file(str(path))
    net,h=init12()
    backbone={k:v for k,v in delta.items()if k.startswith('backbone.')}
    counts=selected['changes']
    assert len(backbone)==counts['dino']+counts['projection']
    if backbone:assert not net.load_state_dict(backbone,strict=False).unexpected_keys
    ext={k[4:]:v for k,v in delta.items()if k.startswith('aux.')}
    status=h.load_state_dict(ext,strict=False)
    assert not status.unexpected_keys
    assert len(ext)==counts['new']+counts['inherited']
    expected=[k for k,_ in h.named_parameters()if mode=='joint' or not k.startswith('base.')]
    assert set(expected)==set(ext)
    return net.eval(),h.eval(),info
def pieces12(idx):
    qs=[];gs=[]
    for i in idx:
        d,answers,mask=item12('train',int(i),True)
        assert len(answers)==len(SCENARIOS)+len(PLAN12['extra_pairs'])+len(PAIR12)
        sup,_=example12(d,answers,mask)
        assert np.all(d['rgb_known'][::2]==d['rgb_known'][1::2])
        qs.append(d);gs.append(sup)
    def gather(values):
        return {k:torch.as_tensor(np.concatenate([q[k]for q in values]),device='cuda')for k in values[0]}
    return gather(qs),gather(gs)
def watched12(net,head):
    return {**{k:v for k,v in net.named_parameters()if v.requires_grad},
        **{'aux.'+k:v for k,v in head.named_parameters()if v.requires_grad}}
def store12(net,h,initial,mode,epoch):
    active=watched12(net,h)
    assert set(active)==set(initial)
    changed={k:v.detach().contiguous().cpu().clone()for k,v in active.items()if not torch.equal(v.detach().cpu(),initial[k])}
    assert all(torch.isfinite(v).all()for v in changed.values())
    d=sum(k.startswith('backbone.0.encoder.')for k in changed)
    g=sum(k.startswith('backbone.')for k in changed)-d
    a=sum(k.startswith('aux.base.')for k in changed)
    e=len(changed)-d-g-a
    assert (e,a,d,g)==((27,48,56,26)if mode=='joint'else(27,0,0,0))
    dest=HEAD12/mode/f'epoch-{epoch}.safetensors'
    if dest.is_file():
        ref=load_file(str(dest))
        assert set(changed)==set(ref) and all(torch.equal(v,ref[n])for n,v in changed.items())
    else:save_file(changed,str(dest))
    return dict(file=dest.name,sha=sha09(dest),changes=dict(new=e,inherited=a,dino=d,projection=g))
def stage12(mode,q,labels):
    cfg=config12()
    assert mode in MODES12 and not SEAL12.exists()
    dest=HEAD12/mode;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'run.json').exists():
        runinfo12(mode);return
    tune=mode=='joint'
    if tune:net,h,_=load12('detail')
    else:net,h=init12()
    ancestor=sha09(HEAD12/'detail'/'run.json')if tune else cfg['parent']
    params=trainable12(net,h,tune)
    initial={k:v.detach().cpu().clone()for k,v in watched12(net,h).items()}
    n=cfg['products'];nb=cfg['products_per_block'];size=cfg['pairs']
    count=len(SCENARIOS)+len(PLAN12['extra_pairs'])+len(PAIR12)
    assert n%nb==0 and (nb*count)%size==0
    steps=n*count//size
    plan=cfg['stages'][mode]
    history=[];start=perf_counter();rates=plan['lr']
    opt=torch.optim.AdamW([dict(params=g,lr=r)for g,r in zip(params,rates,strict=True)],weight_decay=.026)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=rates,total_steps=plan['epochs']*steps,pct_start=.145,div_factor=12.,final_div_factor=40.)
    print('start',mode,'updates',steps*plan['epochs'],'RGB pairs',n*count,'group params',[sum(v.numel()for v in g)for g in params],flush=True)
    for epoch in range(1,plan['epochs']+1):
        seed=cfg['seed']+100*epoch+3000*int(tune)
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        h.train();h.base.train(tune);net.eval()
        losses=[]
        for block,group in enumerate(rng.permutation(n).reshape(-1,nb)):
            d,t=pieces12(group)
            for j in torch.randperm(len(t['y'])//2,device='cuda').split(size):
                index=(2*j[:,None]+torch.arange(2,device='cuda')).flatten()
                obs=batch_select(d,index)
                target=batch_select(t,index)
                opt.zero_grad(set_to_none=True)
                out=forward12(net,h,obs,True)
                loss=loss12(obs,target,out)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params[0],1.45,error_if_nonfinite=True)
                if tune:
                    torch.nn.utils.clip_grad_norm_(params[1],.63,error_if_nonfinite=True)
                    torch.nn.utils.clip_grad_norm_(params[2]+params[3],.34,error_if_nonfinite=True)
                opt.step();schedule.step()
                losses.append(float(loss.detach()))
            del d,t,obs,target,out,loss
            if (block+1)%5==0:print(mode,epoch,'batch',len(losses),steps,'cost',round(float(np.mean(losses[-160:])),4),'sec',round(perf_counter()-start,1),flush=True)
        assert len(losses)==steps
        h.eval();net.eval()
        val=propose12(net,h,q)
        dev=develop12(val,labels,.05);safe=develop12(val,labels,.02)
        for rec,limit in [(dev,.05),(safe,.02)]:
            assert rec['fp']<=limit*rec['normal']and rec['neutral_fp']<=limit*rec['neutral_controls']
        record=dict(epoch=epoch,dev=dev,careful=safe,mean_loss=float(np.mean(losses)),**store12(net,h,initial,mode,epoch))
        history.append(record)
        print('dev',mode,epoch,dev,'time',round(perf_counter()-start,1),flush=True)
    selected=max(history,key=lambda r:r['dev']['utility'])
    frozen_file(dest/'run.json',dict(config=cfg,name=mode,parent=ancestor,updates=steps*plan['epochs'],history=history,selected=selected))
    print('choice',mode,selected['epoch'],selected['sha'],flush=True)
def train12():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    print('selecting from development only',flush=True)
    q,t=data12('dev')
    for mode in MODES12:
        stage12(mode,q,t)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':train12()
