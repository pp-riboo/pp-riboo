"""Optimization and development selection of the reference-conditioned dense comparison head."""
from evidence33 import *
from fit28 import digest28,raw28,readout28,load_file,save_file
WEIGHTS33=S33/'head'
METHOD33=WEIGHTS33/'setup.json'
COMPLETE33=WEIGHTS33/'log.json'
FINAL33=WEIGHTS33/'reloaded.json'
RUN33=dict(epochs=12,batch=16,peak=.00067,decay=.013,seed=SCHEME33['seed'],selection='0.60 color and 0.40 neutral development. 72% synthetic pairs, 28% group changes. .32 score ordering, .24 correct top location, .34 location at 5% nominal alarm budget, .10 top two. Validation poses get the same subpixel perturbations each epoch. No physical evaluation labels or photos. Earliest high score wins.',
     trainer='AdamW, cosine OneCycle warmup 11%, BF16 convolutions, float32 probability and losses, max gradient 1.1. Keep detector and DINOv2 fixed for this comparison. Learn the dense head on paired intervals. Preserve teacher hashes.',
     scope='Development uses registered training camera proxies only. This is not performance given just a photograph.')
def recipe33():
    assert read09(RULEF33)==designmaps33()
    items={z+'-'+origin:sha09(FIELD33/(z+'-'+origin+'.json'))for z in ('dev','train')for origin in ('omr','scan')}
    return dict(base=sha09(RESULT28),data=items,features=sha09(RULEF33),check=sha09(LEARN28/'reload.json'),run=RUN33,logic=SCHEME33,
        response=READ33,modules=codes24('fit33 compare33 evidence33 maps33 dense28 observe28 fit28 geometry29 pose32 draw32'))
def create33():
    seed25(RUN33['seed'])
    model=latest28()
    model.net.eval().requires_grad_(False);model.branch.eval().requires_grad_(False)
    model.identity.eval().requires_grad_(False)
    torch.manual_seed(RUN33['seed']+41)
    head=Compare33().cuda()
    return model,head
def train33():
    if COMPLETE33.is_file():return read33()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    model,head=create33()
    epochs=RUN33['epochs'];batch=RUN33['batch']
    teacher=digest28(model.net);aux=digest28(model.branch)
    start=perf_counter();data=data33('train')
    dev=data33('dev')
    groups=[order33(data,k,batch)for k in range(1,epochs+1)]
    steps=sum(map(len,groups))
    route=[hashlib.sha256(np.concatenate(x).tobytes()).hexdigest()for x in groups]
    setup=dict(fixed=teacher,aux=aux,initial=digest28(head),schedule=recipe33(),training_images=data.count,
       nominal_and_removed=data.rendered,group_observations=data.count-data.rendered,dev_images=dev.count,
       steps=steps,params=sum(p.numel()for p in head.parameters()),routes=route)
    frozen_file(METHOD33,setup)
    print('loaded',data.count,dev.count,'images',steps,'updates, parameters',setup['params'],int(perf_counter()-start),'s',flush=True)
    rate=RUN33['peak']
    opt=torch.optim.AdamW(head.parameters(),lr=rate,weight_decay=RUN33['decay'])
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=rate,pct_start=.11,total_steps=steps,final_div_factor=17.)
    log=[];step=0
    for epoch,batches in enumerate(groups,1):
        torch.manual_seed(SCHEME33['seed']+93*epoch)
        counts=torch.zeros(6,device='cuda');seen=0
        head.train()
        for idx in batches:
            opt.zero_grad(set_to_none=True)
            x,r,y,k,can=sample33(data,idx,True)
            pred,token=live33(model,x)
            z=readout33(head,x,r,can,pred,token)
            loss,stats=objective33(z,y,r,k)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.1,error_if_nonfinite=True)
            opt.step();sched.step()
            step+=1;seen+=len(idx);counts+=stats*len(idx)
            if step==1:
                assert all(p.grad is None for p in model.net.parameters())
                assert all(p.grad is None for p in model.branch.parameters())
                assert all(p.grad is not None for p in head.parameters())
            if step%240==1:
                print('learn',epoch,step,'/',steps,round(float(counts[0]/seen),5),int(perf_counter()-start),'seconds',flush=True)
        assert seen in (data.count,data.count+1)and digest28(model.net)==teacher and digest28(model.branch)==aux
        assert digest28(head)!=setup['initial']
        measured=portfolio33(model,head,dev,batch)
        checkpoint=WEIGHTS33/('residual-%02d.safetensors'%epoch)
        states=raw28(head)
        if checkpoint.exists():
            reference=load_file(str(checkpoint))
            assert set(reference)==set(states)and all(torch.equal(v,reference[k])for k,v in states.items())
        else:save_file(states,str(checkpoint))
        info=dict(epoch=epoch,sha=sha09(checkpoint),checkpoint=checkpoint.name,seen=seen,step=step,
                  loss=(counts/seen).cpu().tolist(),validation=measured,order=route[epoch-1])
        frozen_file(checkpoint.with_suffix('.json'),info)
        log.append(info)
        print('development',epoch,measured['merit'],present33(measured),int(perf_counter()-start),'s',flush=True)
    assert step==steps
    winner=max(log,key=lambda r:r['validation']['merit'])
    frozen_file(COMPLETE33,dict(rule=sha09(METHOD33),log=log,chosen=winner,approved=False))
    print('picked',winner['epoch'],winner['validation']['merit'],flush=True)
def read33():
    p=read09(COMPLETE33);rules=read09(METHOD33)
    assert sha09(METHOD33)==p['rule']and rules['schedule']==recipe33()
    assert p['chosen']==max(p['log'],key=lambda d:d['validation']['merit'])
    assert len(p['log'])==RUN33['epochs']and p['log'][-1]['step']==rules['steps']
    for s in p['log']:
        f=WEIGHTS33/s['checkpoint']
        assert s['sha']==sha09(f)and s==read09(f.with_suffix('.json'))
    return p
def load33():
    model,head=create33()
    record=read33()
    win=record['chosen'];cfg=read09(METHOD33)
    assert digest28(model.net)==cfg['fixed']and digest28(model.branch)==cfg['aux']and digest28(head)==cfg['initial']
    head.load_state_dict(load_file(str(WEIGHTS33/win['checkpoint'])),strict=True)
    assert digest28(head)!=cfg['initial']
    return model,head.requires_grad_(False).eval()
def verify33():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    model,head=load33()
    dev=data33('dev')
    scores=portfolio33(model,head,dev,RUN33['batch'])
    chosen=read33()['chosen']
    assert scores==chosen['validation']
    frozen_file(FINAL33,dict(state=sha09(COMPLETE33),epoch=chosen['epoch'],reproduced=scores,
                verification='Reloaded all selected tensors into a fresh head. Identical location/rounded confidence hashes and aggregate development metrics for color and neutral.'))
    print('replayed',chosen['epoch'],scores['merit'],flush=True)
if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='train':train33()
        elif action=='verify':verify33()
        else:raise ValueError('unknown action')
