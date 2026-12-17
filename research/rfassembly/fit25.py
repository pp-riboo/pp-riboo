"""Model 25. Context-aware mask loss on the existing shared detector, without overwriting the pose/identity trunk."""
from metrics25 import *
from concurrent.futures import ThreadPoolExecutor
ROOT25=S25/'mask'
REC25=ROOT25/'run.json'
START25=ROOT25/'train.json'
TRAINING25=dict(seed=SEED25,epochs=4,batch=8,rate=.000115,warm=.10,
 supervision='Each epoch uses the whole 352-product CAD pool, two mobile training views for every frame with labels, all v04 and 640 scattered replays. One shared RF-DETR-Seg Small model. Native decoder and mask loss only. Disable unmatched negatives whose centers or at least two inner corners lie in unknown foreground. Preserve v20 DINOv2 and the existing descriptor.',
 validation=EVAL25,acceptance='Require spread control F1 >=.955 and <=1.25 definite background boxes per camera image on development. Choose the highest utility among eligible snapshots including the unchanged baseline, then the earliest epoch. No approval.')
def prior25():
    p=read09(S25/'prior.json')
    assert p['weights']==record21()['chosen']['sha']and p['code']==codes24('metrics25 sampling25')
    assert p['checks']==sha09(MAP24/'dev.json')and p['scenes']==sha09(CAD25/'dev.json')
    return p
def recipe_fit25():
    return dict(method=TRAINING25,scripts=codes24('fit25 metrics25 sampling25 render25 reserve25 detect21 train proposals21'),prior=sha09(S25/'prior.json'),
        inputs=sha09(INPUT24),traces={k:[sha09(CAD25/(k+'.json')),sha09(MAP24/(k+'.json'))]for k in ('train','dev')},
        start=sha09(EXPERIMENT21/'run.json'),selection=record21()['chosen']['sha'],architecture='RF-DETR-Seg Small with internal DINOv2 and shared v20 identity branch',rfdetr=rf21.version('rfdetr'))
def params25(net):
    net.requires_grad_(True);net.backbone.requires_grad_(False)
    return [p for p in net.parameters()if p.requires_grad]
def profile25(states,initial):
    assert set(states)==set(initial)
    d=defaultdict(Counter)
    for k,v in states.items():
        assert torch.isfinite(v).all()
        group=d[k.split('.')[0]]
        changed=not torch.equal(v,initial[k])
        group['tensors']+=1;group['changed']+=int(changed)
        group['elements']+=v.numel();group['updated_elements']+=v.numel()*int(changed)
    return {k:dict(v)for k,v in d.items()}
def input_cycle25(rows,dataset,bs,workers=3):
    # Limit the number of prefetched batches. Randomness is entirely determined by the row-local seed.
    with ThreadPoolExecutor(workers)as group:
        def loadbatch(j):
            return [take25(dataset,a)for a in rows[j:j+bs]]
        buffer=deque()
        for j in range(0,len(rows),bs):
            buffer.append(group.submit(loadbatch,j))
            if len(buffer)>=workers+2:yield buffer.popleft().result()
        while buffer:yield buffer.popleft().result()
def score_key25(row):
    z=row['dev']['best']
    return z['eligible'],z['objective'],-row['epoch']
def learned25():
    r=read09(REC25)
    assert r['setup']==sha09(START25)and read09(START25)==recipe_fit25()
    assert r['choice']==max(r['history'],key=score_key25)
    for q in r['history'][1:]:assert sha09(ROOT25/q['file'])==q['sha']
    return r
def load25(epoch=None):
    r=learned25()
    z=r['choice']if epoch is None else r['history'][epoch]
    model,head=shared21()
    if z['epoch']:
        delta=load_file(str(ROOT25/z['file']))
        assert set(delta)==set(segment21(model.net))
        gaps=model.net.load_state_dict(delta,strict=False)
        assert not gaps.unexpected_keys and all(k.startswith('backbone.')for k in gaps.missing_keys)
    assert trunk21(model.net)==r['trunk']
    return model,head
def fit25():
    seed25();unit25()
    assert not REC25.exists()and not any(ROOT25.glob('weights-*.safetensors'))
    ref=prior25()
    frozen_file(START25,recipe_fit25())
    train=samples25();dev=mobile_dev25();dense=dense25()
    model,head=shared21();net=model.net
    initial=segment21(net);freeze=trunk21(net)
    tmp,criterion=rf21.model(START21/'detector.safetensors');del tmp
    costs=Sparse25(criterion)
    params=params25(net)
    npar=sum(t.numel()for t in params)
    assert npar==7827529
    bs=TRAINING25['batch'];ep=TRAINING25['epochs'];lr=TRAINING25['rate']
    rows=[index25(*train,SEED25+i)for i in range(1,ep+1)]
    total=sum(math.ceil(len(z)/bs)for z in rows)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=1.e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=total,pct_start=TRAINING25['warm'],final_div_factor=20.)
    timeline=[dict(epoch=0,updates=0,dev=ref['score'])]
    print('trainable',npar,'tensors',len(params),'steps',total,'replay',len(train[1]),'DINO frozen',flush=True)
    tic=perf_counter();steps=0
    for i,batch in enumerate(rows,1):
        net.train()
        for module in net.modules():
            if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
        net.backbone.eval()
        total_loss=torch.zeros(4,device='cuda')
        examples=0;units=0;regions=0
        for j,inputs in enumerate(input_cycle25(batch,train,bs),1):
            opt.zero_grad(set_to_none=True)
            x,g,hidden=batch25(inputs)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output=net(x);loss,detail=costs(output,g,hidden)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True)
            opt.step();sched.step();steps+=1
            total_loss+=torch.stack([loss.detach(),detail['loss_mask_dice'].detach(),detail['loss_bbox'].detach(),hidden.float().mean()])
            examples+=len(inputs);units+=sum(len(t['labels'])for t in g);regions+=sum(t['unassigned']is not None for t in inputs)
            if j==1 or j%100==0 or examples==len(batch):
                print('mask',i,j,steps,'/',total,'examples',examples,'objectives',[round(p,4)for p in (total_loss/j).tolist()],'sec',int(perf_counter()-tic),flush=True)
        assert examples==len(batch)and regions==len(train[0])*2
        assert trunk21(net)==freeze
        state=segment21(net);summary=profile25(state,initial)
        path=ROOT25/f'weights-{i}.safetensors'
        assert not path.exists()
        save_file(state,str(path))
        report=validate25(net,dev,dense)
        trial=dict(epoch=i,updates=steps,examples=examples,loss=(total_loss/j).tolist(),supervised_objects=units,real=regions,
                 sources=dict(Counter(x[0]for x in batch)),order=hashlib.sha256(json.dumps(batch).encode()).hexdigest(),
                 dev=report,file=path.name,sha=sha09(path),changes=summary)
        frozen_file(ROOT25/f'epoch-{i}.json',trial)
        timeline.append(trial)
        print('dev',i,say25(report),int(perf_counter()-tic),'seconds',flush=True)
    assert steps==total
    best=max(timeline,key=score_key25)
    frozen_file(REC25,dict(setup=sha09(START25),updates=steps,trunk=freeze,parameters=npar,history=timeline,choice=best))
    print('selected',best['epoch'],say25(best['dev']),flush=True)
    learned25()
if __name__=='__main__':fit25()
