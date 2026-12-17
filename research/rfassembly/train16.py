"""GPU learning for visible silhouette and occlusion. One frozen feature encoder, alternative decoders."""
from amodal16 import *
SPEC16=dict(seed=PLAN16['seed']+218,batch=24,epochs=12,rate=[.00043,.00105],
         schedule='AdamW one cycle. All v15 inherited foreground weights fine-tuned, decoder extensions from random init. Precomputed v12 joint encoder features.',
         switch='Both branches see the same images and requests. The image control has no object input, so both queries use a union foreground in training on paired composites.',
         selection='Highest development evaluation16 utility for each head. Compare both on the original dev camera before selecting one route. No tuning against the test files.')
def learnbase16():
    return dict(spec=SPEC16,source={n:sha09(A/n)for n in ['train16.py','amodal16.py','evidence16.py','prompt15.py']},
       base=sha09(CACHE16/'plan.json'),token={k:sha09(CACHE16/(k+'.json'))for k in ['train','dev']},
       parent={k:hist15(k)['best']['sha256']for k in VAR16})
def picked16(mode):
    assert mode in VAR16
    d=read09(FIT16/mode/'run.json')
    assert d['source']==learnbase16()and d['selected']==max(d['history'],key=lambda a:a['utility'])
    p=FIT16/mode/d['selected']['file'];assert sha09(p)==d['selected']['sha']
    return d
def model16(mode):
    q=picked16(mode)
    k=Occluded16(mode=='target')
    k.load_state_dict(load_file(str(FIT16/mode/q['selected']['file'])))
    return k.cuda().eval()
def tracked16(model,start):
    hist={}
    for name,z in model.named_parameters():
        cat='new'if name.startswith(('detail16.','mask16.','global16.'))else 'inherited'
        v=hist.setdefault(cat,dict(weights=0,tensors=0,changed=0))
        v['weights']+=z.numel();v['tensors']+=1
        assert torch.isfinite(z).all()
        if not torch.equal(z,start[name]):v['changed']+=1
    return hist
def image_control16(d,m):
    idx=torch.as_tensor(np.flatnonzero(m['condition']=='switch'),device='cuda')
    assert torch.equal(d['index'][idx[::2]],d['index'][idx[1::2]])
    # A non-conditioned segmentation should never be asked to output two incompatible answers.
    a,b=d['truth'][idx[::2]],d['truth'][idx[1::2]]
    allmask=a.maximum(b)
    allmask[:,2]=0
    tmp=d.copy()
    tmp['truth']=tmp['truth'].clone()
    tmp['truth'][idx]=allmask.repeat_interleave(2,dim=0)
    return tmp
def run_train16(mode,d,meta,v,dev):
    folder=FIT16/mode;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'run.json').is_file():return picked16(mode)
    if mode=='image':d=image_control16(d,meta)
    torch.manual_seed(SPEC16['seed'])
    net=restored16(mode)
    base={k:w.detach().clone()for k,w in net.named_parameters()}
    params=[[],[]]
    for k,w in net.named_parameters():params[int(k.startswith(('detail16.','mask16.','global16.')))].append(w)
    opt=torch.optim.AdamW([dict(params=a)for a in params],weight_decay=.022)
    batch=SPEC16['batch'];steps=(len(d['index'])+batch-1)//batch;epochs=SPEC16['epochs']
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,SPEC16['rate'],epochs=epochs,steps_per_epoch=steps,pct_start=.096)
    updates=0;history=[];tic=perf_counter()
    print('training',mode,len(d['index']),steps*epochs,tracked16(net,base),flush=True)
    for epoch in range(1,epochs+1):
        net.train()
        total=0.
        rng=torch.Generator(device='cuda').manual_seed(SPEC16['seed']+epoch*331)
        for j,ids in enumerate(torch.randperm(len(d['index']),device='cuda',generator=rng).split(batch)):
            opt.zero_grad(set_to_none=True)
            loss=objective16(net,d,ids);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.15,error_if_nonfinite=True)
            opt.step();sch.step()
            updates+=1;total+=loss.detach()
        result=evaluation16(net,v,dev)
        file=folder/f'epoch-{epoch:02}.safetensors'
        if file.exists():
            w=load_file(str(file))
            for k,z in net.state_dict().items():torch.testing.assert_close(z.cpu(),w[k],rtol=.000002,atol=.000002)
        else:save_file({k:v.detach().cpu().contiguous()for k,v in net.state_dict().items()},str(file))
        rec=dict(**result,loss=float(total/steps),epoch=epoch,updates=updates,weights=tracked16(net,base),file=file.name,sha=sha09(file))
        assert all(z['tensors']==z['changed']for z in rec['weights'].values())
        history.append(rec)
        print('dev',mode,epoch,updates,round(rec['utility'],4),'photo visible',round(rec['dev']['photo']['visible'],4),
            'covered rods, blocks, crowd',*(round(rec['dev'][k]['outline'],3)for k in ('rods','blocks','crowded_cover')),
            'dual',rec['dev']['switch']['both'],'sec',round(perf_counter()-tic,1),flush=True)
    chosen=max(history,key=lambda q:q['utility'])
    frozen_file(folder/'run.json',dict(source=learnbase16(),history=history,selected=chosen,updates=updates))
    again=evaluation16(model16(mode),v,dev)
    assert abs(chosen['utility']-again['utility'])<.0002
    print('reloaded',mode,chosen['epoch'],chosen['sha'],flush=True)
def run16():
    assert not LOCK16.is_file()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    x,meta=join16('train');v,dev=join16('dev')
    print('cached',len(x['index']),len(v['index']),flush=True)
    for method in VAR16:run_train16(method,x,meta,v,dev)
if __name__=='__main__':run16()
