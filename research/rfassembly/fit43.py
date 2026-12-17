"""Train the same detector and its internal DINOv2 with two matched objectives. No tests or historical photos here."""
from measure43 import *
import sys,json,os
MODELS43=S43/'models'
START43=MODELS43/'frozen.json'
DECISION43=MODELS43/'development.json'
RECHECK43=MODELS43/'reload.json'
def spec43():
    assert read09(LIST43)['rules']==constraints43()
    h=history26('joint')['choice']
    return dict(training=constraints43(),weight=h['sha'],base='26-joint',step=sha09(LIST43),rule=RULE_EVAL43,loss=LOSS43,
            src=codes24('fit43 measure43 emphasis43 lessons43 sampling25 predict27 camera27 metrics25 advance26 scores26 mix26 distance20 harvest43'),
            seed=SEED43,parameters='AdamW, beta defaults, decay .015, one cycle warmup 11%, final division factor 18, clipping .6 for native boxes and masks and 1.5 for the other groups. BF16 autocast. No source file paths or upload.',
            automatic=False)
def setup_training43():
    old=initial43();old['score']=merit43(old,old)
    frozen_file(START43,dict(settings=spec43(),previous=old))
    print('development reference',short43(old),flush=True)
def controls43():
    d=read09(START43)
    assert d['settings']==spec43() and d['previous']['weights']==history26('joint')['choice']['sha']
    return d['previous']
def summary43(arm):
    assert arm in ARMS43
    root=MODELS43/arm
    data=read09(root/'run.json')
    assert data['plan']==sha09(START43)and data['inputs']==sha09(root/'inputs.json')
    assert len(data['checkpoints'])==STAGES43
    for e,info in enumerate(data['checkpoints'],1):
        f=root/info['file']
        assert info['arm']==arm and info['epoch']==e
        assert f.resolve()==f and f.parent==root and info['sha']==sha09(f)and read09(f.with_suffix('.json'))==info
    return data
def digest43(d):
    h=hashlib.sha256()
    for k in sorted(d):
        v=d[k]
        h.update(k.encode())
        h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def stream_moments43(d,seq,replay):
    # Avoid reserving the full image bank on the GPU during optimization. Identical order and transforms.
    batch=NS(anchor=d.anchor[seq.cpu()].cuda(),labels=d.labels[seq],confidence=d.confidence[seq],
             replay=d.replay,yold=d.yold)
    return moments43(batch,torch.arange(len(seq),device='cuda'),replay)
def fit43(arm):
    assert arm in ARMS43
    controls43()
    root=MODELS43/arm
    if (root/'run.json').is_file():summary43(arm);return
    assert not DECISION43.exists()
    seed25(SEED43);torch.set_num_threads(2);cv2.setNumThreads(1)
    w,h,groups,fixed,criterion=models43()
    start=delta26(w,h)
    teacher=trunk21(fixed.net)
    ticks=perf_counter();d=extended43()
    seq,visits=plan43(d)
    d.anchor=d.anchor.cpu()
    torch.cuda.empty_cache()
    data,maskseq,ref=updates43()
    schedule=hashlib.sha256(json.dumps(maskseq).encode()).hexdigest()
    batches=iter(cycle43(data,maskseq,ref))
    rates=PREFER43['rate']
    total=sum(len(q[0])for q in seq)
    needed=math.ceil(len(maskseq)/PREFER43['rf_batch'])
    assert total>=needed*PREFER43['rf_period']
    cues=dict(plan=sha09(START43),initial=digest43(start),teacher=teacher,visits=visits,
            weights={k:[len(g),sum(q.numel()for q in g)]for k,g in groups.items()},steps=total,
            image_permutation=schedule,masks=len(maskseq),segmentation_steps=needed)
    frozen_file(root/'inputs.json',cues)
    for name in ARMS43:
        path=MODELS43/name/'inputs.json'
        if path.exists():assert read09(path)==cues
    opt=torch.optim.AdamW([dict(params=g,lr=rates[k])for k,g in groups.items()],weight_decay=.015)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[rates[k]for k in groups],total_steps=total,pct_start=.11,final_div_factor=18.)
    seen=0;masks=0;imgs=0;history=[]
    print(arm,'init joint 26',len(codes43()),'designs',total,'updates',needed,'RF steps',round(perf_counter()-ticks,1),'s',flush=True)
    for epoch,(indexes,replay)in enumerate(seq,1):
        torch.manual_seed(SEED43+61*epoch)
        w.net.eval();h.train()
        roll=torch.zeros(10,device='cuda');aux=torch.zeros(1,device='cuda');current=0
        for j,(sub,prior)in enumerate(zip(indexes,replay,strict=True),1):
            opt.zero_grad(set_to_none=True)
            x,y,reliability=stream_moments43(d,sub,prior)
            objective,detail=loss43(arm,w,h,fixed,x,y,reliability,d.depth)
            objective.backward();roll+=detail
            if seen%PREFER43['rf_period']==0 and imgs<len(maskseq):
                batch=next(batches)
                value=mask_step26(w.net,criterion,batch)
                (CONF26['mask_scale']*value).backward()
                aux+=value.detach();w.net.eval()
                masks+=1;current+=1;imgs+=len(batch)
            for name,params in groups.items():
                if name=='segment'and params[0].grad is None:continue
                torch.nn.utils.clip_grad_norm_(params,.6 if name=='segment'else 1.5,error_if_nonfinite=True)
            opt.step();sched.step();seen+=1
            if seen==1 or seen%300==0 or j==len(indexes):
                info=[round(v,4)for v in (roll[[0,4,6,9]]/j).tolist()]
                print(arm,epoch,seen,total,'loss,pair,class,ranking',info,'masks',imgs,'elapsed',int(perf_counter()-ticks),'s',flush=True)
        assert trunk21(fixed.net)==teacher and trunk21(w.net)!=teacher
        saved=delta26(w,h)
        diff=changed26(saved,start)
        assert all(diff[k]['updated']>0 for k in ('segment','dino','head','projection'))
        file=root/('epoch-%02d.safetensors'%epoch)
        if not file.exists():save_file(saved,str(file))
        else:
            candidate=load_file(str(file))
            assert set(candidate)==set(saved)and all(torch.equal(candidate[k],v)for k,v in saved.items())
            del candidate
        item=dict(arm=arm,epoch=epoch,steps=seen,masks=masks,frames=imgs,change=diff,
                  loss=(roll/j).tolist(),mask_loss=float((aux/current).item()),sha=sha09(file),file=file.name,digest=digest43(saved))
        frozen_file(file.with_suffix('.json'),item)
        history.append(item)
        print('checkpoint',arm,epoch,{k:v['updated']for k,v in diff.items()},flush=True)
    assert seen==total and masks==needed and imgs==len(maskseq)
    assert next(batches,None)is None
    frozen_file(root/'run.json',dict(plan=sha09(START43),inputs=sha09(root/'inputs.json'),checkpoints=history))
    summary43(arm)
    print('completed',arm,seen,imgs,masks,round(perf_counter()-ticks,1),'s',flush=True)
def reload43(arm,epoch):
    if arm=='joint':
        assert epoch==0
        return reload26('joint')
    item=summary43(arm)['checkpoints'][epoch-1]
    assert item['epoch']==epoch and item['arm']==arm
    file=MODELS43/arm/item['file']
    current,head,_=fresh43()
    state=load_file(str(file))
    assert sha09(file)==item['sha']and set(state)==set(delta26(current,head))
    head.load_state_dict({k[5:]:v for k,v in state.items()if k.startswith('head.')},strict=True)
    gap=current.net.load_state_dict({k:v for k,v in state.items()if not k.startswith('head.')},strict=False)
    assert not gap.unexpected_keys and digest43(delta26(current,head))==item['digest']
    current.net.eval();head.eval()
    return current,head
def single_dev43(arm,epoch,old):
    seed25(SEED43);cv2.setNumThreads(1);torch.set_num_threads(2)
    net,h=reload43(arm,epoch)
    info=summary43(arm)['checkpoints'][epoch-1]
    q=measure43(net,h)
    assert digest43(delta26(net,h))==info['digest']
    row=dict(arm=arm,epoch=epoch,weights=info['sha'],**q)
    row['score']=merit43(row,old);return row
def each_dev43(arm):
    old=controls43()
    for e in range(1,STAGES43+1):
        p=MODELS43/arm/('dev-%02d.json'%e)
        if not p.exists():
            t=single_dev43(arm,e,old)
            frozen_file(p,dict(plan=sha09(START43),item=t))
        record=read09(p);assert record['plan']==sha09(START43)
        print('development',short43(record['item']),flush=True)
def key43(r):return r['score']['allowed'],r['score']['merit'],-r['epoch']
def decision43():
    old=controls43();rows={'joint':old};studied=[old];hashes={}
    for arm in ARMS43:
        sessions=summary43(arm)['checkpoints'];points=[]
        for epoch in range(1,STAGES43+1):
            p=MODELS43/arm/('dev-%02d.json'%epoch)
            value=read09(p)
            assert value['plan']==sha09(START43)
            row=value['item']
            assert row['epoch']==epoch and row['arm']==arm and row['weights']==sessions[epoch-1]['sha']and row['score']==merit43(row,old)
            points.append(row);hashes[arm+str(epoch)]=sha09(p)
        rows[arm]=max(points,key=key43)
        studied.extend(points)
    assert read09(MODELS43/'repeat'/'inputs.json')==read09(MODELS43/'rank'/'inputs.json')
    assert rows['repeat']['weights']!=rows['rank']['weights']
    chosen=max(studied,key=key43)
    if chosen['score']['merit']<old['score']['merit']+.003:chosen=old
    return dict(study=sha09(START43),records=hashes,arms=rows,chosen=chosen['arm'],automatic=False)
def select43():
    result=decision43()
    for n,d in result['arms'].items():print('candidate',short43(d),flush=True)
    frozen_file(DECISION43,result)
    print('development selection',result['chosen'],flush=True)
def check_load43():
    plan=decision43()
    assert read09(DECISION43)==plan
    record={}
    for key,stats in plan['arms'].items():
        w,h=reload43(key,stats['epoch'])
        if key=='joint':assert trunk21(w.net)==read09(MODELS43/'repeat'/'inputs.json')['teacher']
        else:assert trunk21(w.net)!=read09(MODELS43/key/'inputs.json')['teacher']
        record[key]=stats['weights']
        print('checked restored',key,stats['epoch'],flush=True)
    frozen_file(RECHECK43,dict(study=sha09(DECISION43),models=record))
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='setup':setup_training43()
        elif x in ARMS43:fit43(x)
        elif x.startswith('dev-'):each_dev43(x[4:])
        elif x=='choose':select43()
        elif x=='check':check_load43()
        else:raise ValueError('unknown phase')
