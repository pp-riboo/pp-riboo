"""Optimize shared target retrieval and segmentation, with an equal-budget image-only control."""
from prompt15 import *
OPTIONS15=dict(seed=PLAN15['seed']+45,epochs=10,batch=24,lr=.00105,
    selection='Best weighted foreground IoU on developer data, with explicit cost for empty controls; break ties by earlier epoch. No evaluation RGB used.',
    backbone='Frozen 12 RF/DINO. Same weights for both branches. No new independent image model.',classes=METHOD15)
def learnset15():
    return dict(plan=OPTIONS15,config=sha09(FEAT15/'setup.json'),sources={k:sha09(A/k)for k in ['prompt15.py','train15.py']},
           inputs={s:sha09(FEAT15/(s+'.json'))for s in ('train','dev')})
def hist15(key):
    h=read09(TRAIN15/key/'report.json')
    assert h['inputs']==learnset15()and h['name']==key
    assert h['best']==max(h['epochs'],key=lambda item:item['selection'])
    p=TRAIN15/key/h['best']['name']
    assert sha09(p)==h['best']['sha256']
    return h
def asset15(name):
    v=hist15(name)
    n=Prompt15(name=='target')
    n.load_state_dict(load_file(str(TRAIN15/name/v['best']['name'])))
    return n.cuda().eval()
@torch.no_grad()
def evaluate15(net,d,m):
    scores=predict15(net,d)
    out=count15(scores,d['mask'],m)
    return dict(selection=rate15(out),details=out)
def changes15(h,initial):
    ok=0
    for k,v in h.named_parameters():
        assert torch.isfinite(v).all()
        if not torch.equal(v,initial[k]):ok+=1
    return ok
def fit15(mode,x,v,meta):
    assert not LOCK15.exists()
    folder=TRAIN15/mode
    if (folder/'report.json').exists():return hist15(mode)
    folder.mkdir(parents=True,exist_ok=True)
    clock=perf_counter()
    torch.manual_seed(OPTIONS15['seed'])
    h=Prompt15(mode=='target').cuda()
    initial={k:v.detach().clone()for k,v in h.named_parameters()}
    parameters=sum(q.numel()for q in initial.values())
    optimizer=torch.optim.AdamW(h.parameters(),lr=OPTIONS15['lr'],weight_decay=.026)
    epochs=OPTIONS15['epochs'];size=OPTIONS15['batch'];n=len(x['index'])
    count=(n+size-1)//size
    schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=OPTIONS15['lr'],epochs=epochs,steps_per_epoch=count,pct_start=.105)
    lineage=[];updates=0
    print('fit15',mode,n,parameters,'trainable',len(initial),'tensors',count*epochs,'steps',flush=True)
    for epoch in range(1,epochs+1):
        h.train();sumcost=0.
        gen=torch.Generator(device='cuda').manual_seed(OPTIONS15['seed']+1000*epoch)
        for idx in torch.randperm(n,device='cuda',generator=gen).split(size):
            optimizer.zero_grad(set_to_none=True)
            loss=supervised15(h,x,idx)
            loss.backward()
            nn.utils.clip_grad_norm_(h.parameters(),1.12,error_if_nonfinite=True)
            optimizer.step();schedule.step()
            updates+=1;sumcost+=loss.detach()
        report=evaluate15(h,v,meta)
        total=changes15(h,initial);assert total==len(initial)
        path=folder/f'checkpoint-{epoch:02}.safetensors'
        if path.is_file():
            previous=load_file(str(path))
            for k,q in h.state_dict().items():torch.testing.assert_close(q.cpu(),previous[k],atol=.000002,rtol=.000002)
        else:save_file({k:v.detach().cpu().contiguous()for k,v in h.state_dict().items()},str(path))
        rec=dict(**report,name=path.name,sha256=sha09(path),epoch=epoch,updates=updates,
                 changed_tensors=total,cost=float(sumcost/count))
        lineage.append(rec)
        print('dev',mode,epoch,updates,'utility',round(rec['selection'],4),'phone/photo,board,pair; CAD/pair',
             *(round(rec['details'][k]['iou'],4)for k in ('scan_photo','scan_markers','scan_switch','omr_switch')),
             'sec',round(perf_counter()-clock,1),flush=True)
    chosen=max(lineage,key=lambda r:r['selection'])
    frozen_file(folder/'report.json',dict(name=mode,inputs=learnset15(),epochs=lineage,best=chosen,updates=updates,params=parameters))
    repeat=evaluate15(asset15(mode),v,meta)
    assert abs(repeat['selection']-chosen['selection'])<.001
    print('checked',mode,chosen['epoch'],chosen['sha256'],flush=True)
    return hist15(mode)
def learn15():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert not LOCK15.exists()
    v,meta=join15('dev')
    train,_=join15('train')
    baseline={s:evaluate15(s,v,meta)for s in ['previous','special','unmodified']}
    frozen_file(TRAIN15/'original.json',dict(inputs=learnset15(),report=baseline))
    for k in METHOD15:fit15(k,train,v,meta)
if __name__=='__main__':learn15()
