"""Paired GPU training. Same seed, batches, augmentations, exposure count, and model capacity in both arms."""
from localize35 import *
from fit28 import raw28,digest28,save_file,load_file
from copy import deepcopy
import collections
MODEL35=S35/'verifier'
KEYS35=['upper','behind']
FORMAT35=dict(plan='Warm phase on 352 products with new camera perturbations. Paired second phase starting at best warm checkpoints using all fitted training cameras and replay of additional views. Compare both layers against the same v34 controls. No evaluation labels.',
           selection='For every checkpoint, development on color and plain cameras. Same grouped criterion as v34. Pick the highest .6 color and .4 plain, earlier epoch wins ties. Both variants retained even if one worsens.',
           engine='AdamW, deterministic CUDA algorithms, mixed BF16 forward, FP32 loss, cosine cycle, 0.12 warmup, gradient norm 1.15, weight decay 0.018. No changes to v26/v28/v33 weights.',
           warm=dict(zones=['extra'],epochs=11,rate=.00082,group_size=8),course=dict(zones=['extra','train'],epochs=6,rate=.00030,group_size=8))
def runfolder35(phase):
    assert phase in ['warm','course']
    return MODEL35/phase
def recipefit35(phase):
    cfg=FORMAT35[phase]
    assert read09(RECORD35)==pack35()
    for name in ['dev']+cfg['zones']:
        table=read09(REGIONS35/(name+'.json'))
        assert table['setup']==sha09(RECORD35)
        assert len(table['images'])==len(collection35(name))
    reg={k:sha09(REGIONS35/(k+'.json'))for k in ['dev']+cfg['zones']}
    return dict(research=RESEARCH35,format=FORMAT35,phase=phase,head=DEC35,inputs=reg,prior=sha09(runfolder35('warm')/'reloaded.json')if phase=='course'else None,
            code=codes24('fit35 localize35 expert35 regions35 crops35 peeling35 policy34 stable33 evidence33 fit28'),hardware='cuda',granted=False)
def build_net35():
    return Local35(shape35()).cuda()
def fitlog35(phase):
    path=runfolder35(phase)
    log=read09(path/'epochs.json')
    assert log['setup']==sha09(path/'recipe.json')
    recipe=read09(path/'recipe.json')
    assert recipe['design']==recipefit35(phase)
    for arm in KEYS35:
        assert len(log['states'][arm])==FORMAT35[phase]['epochs']
        assert log['selected'][arm]==max(log['states'][arm],key=lambda row:row['result']['merit'])
        for row in log['states'][arm]:
            f=path/row['model']
            assert sha09(f)==row['digest']and read09(f.with_suffix('.json'))==row
    return log
def trained35(phase,arm):
    path=runfolder35(phase)
    log=fitlog35(phase)
    if (path/'reloaded.json').is_file():assert read09(path/'reloaded.json')['hash']==sha09(path/'epochs.json')
    model=build_net35()
    f=path/log['selected'][arm]['model']
    model.load_state_dict(load_file(str(f)),strict=True)
    return model.eval()
def schedule35(phase,epoch):
    rng=np.random.default_rng(RESEARCH35['seed']+(0 if phase=='warm'else 10000)+37*epoch)
    keys=[(z,i)for z in FORMAT35[phase]['zones']for i in scenes35('train')]
    rng.shuffle(keys)
    plan=[]
    for z,i in keys:
        frames=rng.permutation(16)
        plan.append([z,int(i),frames.tolist(),rng.integers(4,size=2).tolist()])
    return plan
def fetch_fit35(unit):
    z,i,seq,turn=unit
    d=region_after35(z,i,'color')
    assert len(d['lengths'])==len(seq)==16
    return d
def batches35(data,unit):
    lens=data['lengths']
    off=np.r_[0,np.cumsum(lens)[:-1]]
    for k in range(2):
        frames=np.asarray(unit[2][8*k:8*k+8])
        n=lens[frames].astype('i')
        assert n.sum()>0
        parent=off[frames,None]+np.arange(max(n))[None]
        ok=np.arange(max(n))[None]<n[:,None]
        selected=parent[ok]
        lookup=np.full_like(parent,-1)
        lookup[ok]=np.arange(len(selected))
        b=block35(data,selected,lookup)
        b['turn']=unit[3][k]
        yield b
def stream35(plan):
    # Bound RAM independent of the number of 3D products. Avoid keeping multiple copies of all RGB crops.
    todo=iter(plan)
    with ThreadPoolExecutor(2)as ex:
        queue=collections.deque()
        for _ in range(min(5,len(plan))):
            p=next(todo);queue.append((p,ex.submit(fetch_fit35,p)))
        while queue:
            entry,fut=queue.popleft()
            value=fut.result()
            u=next(todo,None)
            if u is not None:queue.append((u,ex.submit(fetch_fit35,u)))
            yield from batches35(value,entry)
def newfit35(phase):
    torch.manual_seed(RESEARCH35['seed'])
    if phase=='warm':
        net=build_net35()
        return {KEYS35[0]:net,KEYS35[1]:deepcopy(net)}
    return {k:trained35('warm',k)for k in KEYS35}
def train_paired35(phase):
    path=runfolder35(phase)
    if (path/'epochs.json').exists():return fitlog35(phase)
    deterministic33();seed25(SEED35);tic=perf_counter()
    jobs=FORMAT35[phase]
    nets=newfit35(phase)
    first={k:digest28(v)for k,v in nets.items()}
    if phase=='warm':assert len(set(first.values()))==1
    schemes=[schedule35(phase,i)for i in range(jobs['epochs'])]
    routes=[hashlib.sha256(json.dumps(u).encode()).hexdigest()for u in schemes]
    steps=2*sum(map(len,schemes))
    cfg=dict(design=recipefit35(phase),initial=first,iterations=steps,orders=routes,
        params={k:sum(p.numel()for p in v.parameters())for k,v in nets.items()})
    frozen_file(path/'recipe.json',cfg)
    opt={k:torch.optim.AdamW(net.parameters(),lr=jobs['rate'],weight_decay=.018)for k,net in nets.items()}
    sched={k:torch.optim.lr_scheduler.OneCycleLR(o,jobs['rate'],total_steps=steps,pct_start=.12,final_div_factor=14.)for k,o in opt.items()}
    print('opened',phase,steps,'steps per arm',cfg['params'],'loading dev',flush=True)
    dev=load_dev35();y=labeleval35()
    states={k:[]for k in KEYS35}
    step=0
    for ix,plan in enumerate(schemes):
        epoch=ix+1
        loss_sum={k:torch.zeros(6,device='cuda')for k in KEYS35}
        sites=0;count=0;positive=0
        for net in nets.values():net.train()
        for batch in stream35(plan):
            for name,net in nets.items():
                # Same view order, stochastic color removal, camera noise, and material perturbation in the two arms.
                torch.cuda.manual_seed(RESEARCH35['seed']+step*13+31)
                opt[name].zero_grad(set_to_none=True)
                prediction=run35(net,batch,name=='behind',True,True)
                loss,values=penalty35(batch,*prediction)
                loss.backward()
                if step==0:assert all(p.grad is not None for p in net.parameters())
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.15,error_if_nonfinite=True)
                opt[name].step();sched[name].step()
                loss_sum[name]+=values
                del prediction,loss,values
            step+=1;count+=1;sites+=len(batch['area']);positive+=batch['positive'].sum()
            if step==1 or step%320==0:
                print(phase,epoch,step,steps,[round(float(x[0]/count),5)for x in loss_sum.values()],int(perf_counter()-tic),'s',flush=True)
        assert count==len(plan)*2
        total=sum(read09(REGIONS35/(z+'.json'))['summary']['sites']for z in jobs['zones'])
        npos=sum(read09(REGIONS35/(z+'.json'))['summary']['positive']for z in jobs['zones'])
        assert sites==total and int(positive)==npos
        for name,net in nets.items():
            o=evaluate35(net,name=='behind',dev,y)
            assert digest28(net)!=first[name]
            file=path/('%s-%02d.safetensors'%(name,epoch))
            state=raw28(net)
            if not file.exists():save_file(state,str(file))
            else:
                prior=load_file(str(file))
                assert set(state)==set(prior)and all(torch.equal(p,prior[k])for k,p in state.items())
            row=dict(epoch=epoch,arm=name,step=step,sites=sites,positive=int(positive),result=o,loss=(loss_sum[name]/count).cpu().tolist(),
                     order=routes[ix],model=file.name,digest=sha09(file))
            frozen_file(file.with_suffix('.json'),row)
            states[name].append(row)
            print('dev',phase,name,epoch,o['merit'],brief35(o),int(perf_counter()-tic),'s',flush=True)
    assert step==steps
    chosen={k:max(rows,key=lambda v:v['result']['merit'])for k,rows in states.items()}
    frozen_file(path/'epochs.json',dict(setup=sha09(path/'recipe.json'),states=states,selected=chosen))
    print('selected',phase,{k:v['epoch']for k,v in chosen.items()},flush=True)
def recheck35(phase):
    deterministic33();seed25(SEED35)
    path=runfolder35(phase);log=fitlog35(phase)
    dev=load_dev35();y=labeleval35()
    verified={}
    for arm in KEYS35:
        net=trained35(phase,arm)
        recalculated=evaluate35(net,arm=='behind',dev,y)
        assert recalculated==log['selected'][arm]['result']
        print('reloaded',phase,arm,log['selected'][arm]['epoch'],recalculated['merit'],brief35(recalculated),flush=True)
        verified[arm]=recalculated
    frozen_file(path/'reloaded.json',dict(hash=sha09(path/'epochs.json'),outputs=verified,exact=True))
def test_batches35():
    deterministic33();seed25(SEED35);tic=perf_counter()
    nets=newfit35('warm')
    assert len(set(map(digest28,nets.values())))==1
    plan=[['extra',i,list(range(16)),[i%4,(i+1)%4]]for i in range(8)]
    visits=0
    for step,batch in enumerate(stream35(plan)):
        for name,net in nets.items():
            torch.cuda.manual_seed(RESEARCH35['seed']+step*13+31)
            net.zero_grad(set_to_none=True)
            loss,v=penalty35(batch,*run35(net,batch,name=='behind',True,True))
            loss.backward()
            assert torch.isfinite(v).all()
        visits+=len(batch['area'])
    assert visits==sum(len(fetch_fit35(q)['area'])for q in plan)
    print('integrity',visits,'sites',round(perf_counter()-tic,2),'s',flush=True)
if __name__=='__main__':
    for op in sys.argv[1:]:
        if op=='check':test_batches35()
        elif op.startswith('reload-'):recheck35(op.split('-')[1])
        else:train_paired35(op)
