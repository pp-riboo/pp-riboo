"""Paper-trail for two controlled continuations from v25. No test path is reachable from fit()."""
from mix26 import *
from collections import OrderedDict
TRAIN26=S26/'model'
RUN26=TRAIN26/'program.json'
CHOSEN26=TRAIN26/'choice.json'
ARMS26=('frozen','joint')
CRITERIA26=dict(identity='CAD-only scoring. Compare value and match on the same observations. Development aggregate .34 mobile RGB, .12 foreground, .20 synthetic full, .14 synthetic unseen designs, .10 partially visible real, .10 legacy. Subscores .4 first, .35 macro first, .25 top three.',
       guard='At .35 require mobile location >= .56, <=2.2 certain outside boxes per view, spread F1 >=.95. Legacy 87-way development top1>=.24 and top3>=.62. Nonpassing branches remain diagnostics. Retain unchanged 25 if needed. Automatic approval remains disabled.',
       previous=.35,eligible_score='prefer eligible, then highest development identity score, then earlier epochs. No score tuning on audit labels.')
def setup26():
    assert read09(PRIOR26)['protocol']==protocol26()
    return dict(recipe=CONF26,criteria=CRITERIA26,code=codes24('advance26 mix26 scores26 library26 harvest26 paired26 fit25 metrics25 sampling25'),
       sources=protocol26(),start=learned25()['choice']['sha'],auxiliary=sha09(EXTRA26),baseline=sha09(PRIOR26),
       fit={k:sha09(PAIRS26/'train'/(k+'.json'))for k in ['mobile','context']},old=sha09(ARM20),modes=list(ARMS26))
def aux_metric26(q):
    return .40*q['first']+.35*q['macro']+.25*q['third']
def grade26(r,detector):
    batch=r['retrieval']
    overall={}
    for k in ('match','value'):
        mob=batch['mobile_raw']['prediction'][k]
        masked=batch['mobile_matte']['prediction'][k]
        cad=batch['context_raw']['prediction'][k]
        score=sum(aux_metric26(q)*a for a,q in [(.34,mob['all']),(.12,masked['all']),(.20,cad['all']),(.14,cad['new']),(.10,mob['low']),(.10,r['prior']['known'])])
        overall[k]=round(score,7)
    rule=max(overall,key=overall.get)
    current=next(row for row in detector['table']if row['cut']==CRITERIA26['previous'])
    preserve=r['prior']['known']
    safety=dict(recall=current['sparse']['recall']>=.56,extras=current['sparse']['extras']<=2.2,
                spread=current['dense'][2]['f1']>=.95,legacy=preserve['first']>=.24 and preserve['third']>=.62)
    return dict(utility=overall[rule],eligible=all(safety.values()),components=safety,rule=rule,choices=overall)
def key26(row):
    q=row['development']
    return (q['eligible'],q['utility'],-row['epoch'])
def delta26(w,h):
    state=OrderedDict(('head.'+k,v.detach().cpu().contiguous().clone())for k,v in h.state_dict().items())
    state.update({k:v.detach().cpu().contiguous().clone()for k,v in w.net.named_parameters()if v.requires_grad})
    return state
def changed26(data,start):
    groups=defaultdict(Counter)
    assert set(data)==set(start)
    for name,v in data.items():
        assert torch.isfinite(v).all()
        g='segment'
        if name.startswith('head.'):g='head'
        if name.startswith('backbone.'):g='projection'
        if name.startswith('backbone.0.encoder.'):g='dino'
        if name.endswith(('.running_mean','.running_var','.num_batches_tracked')):g='bn'
        q=groups[g]
        q['items']+=1;q['elements']+=v.numel()
        if not torch.equal(v,start[name]):
            q['updated']+=1;q['changed_parameters']+=v.numel()
            q['diff_squared']+=float((v.float()-start[name].float()).square().sum())
    for v in groups.values():assert v['diff_squared']>0
    return {k:dict(v)for k,v in groups.items()}
def base26():
    old=read09(PRIOR26)['results'];sensor=learned25()['choice']['dev']
    return dict(epoch=0,arm='base',identity=old,location=sensor,development=grade26(old,sensor))
def fit26(arm):
    assert arm in ARMS26 and not CHOSEN26.exists()
    seed25(SEED26)
    root=TRAIN26/arm
    frozen_file(RUN26,setup26())
    if (root/'run.json').exists():return history26(arm)
    assert not any(root.glob('weights-*.safetensors'))
    current,head,groups,teacher,criterion=make_literal26(arm)
    frozen=trunk21(teacher.net)
    before=delta26(current,head)
    original=stampweights20({k:w for k,w in before.items()if k.startswith('head.')})
    fit=training26()
    batches,signatures=schedule26(fit)
    data=samples25();replay=index25(*data,SEED26+751)
    order=hashlib.sha256(json.dumps(replay).encode()).hexdigest()
    masks=iter(input_cycle25(replay,data,STEP26))
    settings=dict(protocol=sha09(RUN26),origin=original,prior=frozen,schedules=signatures,mask_order=order,segmentation_examples=len(replay),
               params={k:dict(layers=len(ps),number=sum(p.numel()for p in ps))for k,ps in groups.items()})
    frozen_file(root/'details.json',settings)
    dev=study26()
    obs=mobile_dev25()
    control=dense25()
    rates=CONF26['rates'];total=sum(len(v[0])for v in batches)
    opt=torch.optim.AdamW([dict(params=ps,lr=rates[k]) for k,ps in groups.items()],weight_decay=.015)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[rates[k]for k in groups],total_steps=total,pct_start=.11,final_div_factor=18.)
    count=0;ms=0;mt=0;tic=perf_counter();history=[]
    print('starting',arm,'images in pairs',len(fit.labels),'RF views',len(replay),'steps',total,'baseline',base26()['development'],flush=True)
    for epoch,(anchors,others)in enumerate(batches,1):
        torch.manual_seed(SEED26+61*epoch)
        current.net.eval();head.train();roll=torch.zeros(7,device='cuda');aux=torch.zeros(1,device='cuda')
        stage_masks=0
        for j,(sub,prior)in enumerate(zip(anchors,others,strict=True),1):
            opt.zero_grad(set_to_none=True)
            xx,labels,reliability=moments26(fit,sub,prior)
            loss,detail=identification26(current,head,teacher,xx,labels,reliability,fit.depth)
            loss.backward();roll+=detail
            if count%SEGFREQ26==0 and mt<len(replay):
                batch=next(masks)
                value=mask_step26(current.net,criterion,batch)
                (CONF26['mask_scale']*value).backward()
                aux+=value.detach();current.net.eval()
                ms+=1;stage_masks+=1;mt+=len(batch)
            for k,v in groups.items():
                if k=='segment' and v[0].grad is None:continue
                torch.nn.utils.clip_grad_norm_(v,.6 if k=='segment'else 1.5,error_if_nonfinite=True)
            opt.step();sched.step();count+=1
            if j==1 or j%240==0 or j==len(anchors):
                print(arm,epoch,count,total,'loss, pair, correctness, mask loss',[(round(float(z),4))for z in (roll[[0,4,6]]/j).tolist()],round((aux/max(stage_masks,1)).item(),4),
                   int(perf_counter()-tic),'s',flush=True)
        assert trunk21(teacher.net)==frozen
        assert (trunk21(current.net)==frozen)==(arm=='frozen')
        state=delta26(current,head)
        differences=changed26(state,before)
        assert ('dino'in differences)==(arm=='joint')
        path=root/f'weights-{epoch}.safetensors'
        assert not path.exists()
        save_file(state,str(path))
        report=assess26(current,head,dev,detail=False)
        detection=validate25(current.net,obs,control)
        evaluation=grade26(report,detection)
        assert all(torch.equal(v,delta)for (k,v),delta in zip(state.items(),delta26(current,head).values(),strict=True))
        item=dict(arm=arm,epoch=epoch,updates=count,mask_examples=mt,mask_updates=ms,mean=(roll/len(anchors)).tolist(),
              mask_loss=float((aux/max(1,stage_masks)).item()),identity=report,location=detection,development=evaluation,change=differences,
              file=path.name,sha=sha09(path))
        frozen_file(path.with_suffix('.json'),item)
        history.append(item)
        print('dev',arm,epoch,evaluation,'detection',say25(detection),int(perf_counter()-tic),'s',flush=True)
    assert count==total and mt==len(replay)
    frozen_file(root/'run.json',dict(inputs=sha09(root/'details.json'),history=history,choice=max(history,key=key26),updates=total))
    result=history26(arm)
    print('selected',arm,result['choice']['epoch'],result['choice']['development'],flush=True)
    return result
def history26(arm):
    root=TRAIN26/arm
    info=read09(root/'run.json')
    assert info['inputs']==sha09(root/'details.json')and read09(root/'details.json')['protocol']==sha09(RUN26)
    assert info['choice']==max(info['history'],key=key26)
    for q in info['history']:
        assert q['arm']==arm and sha09(root/q['file'])==q['sha']
        assert read09((root/q['file']).with_suffix('.json'))==q
    return info
def decision26():
    assert setup26()==read09(RUN26)
    options=[base26()]
    details=[]
    for arm in ARMS26:
        options.append(history26(arm)['choice'])
        details.append(read09(TRAIN26/arm/'details.json'))
    for k in ('origin','prior','schedules','mask_order','segmentation_examples'):
        assert details[0][k]==details[1][k]
    chosen=max(options,key=key26)
    assert chosen['development']['eligible']
    out=dict(arms=[{k:v[k]for k in ['arm','epoch','development']}for v in options],
        protocol=sha09(RUN26),best=chosen['arm'],epoch=chosen['epoch'],readout=chosen['development']['rule'],approved=False,
        input_order_equal=True,parents={k:sha09(TRAIN26/k/'run.json')for k in ARMS26})
    frozen_file(CHOSEN26,out)
    print(out,flush=True)
def reload26(arm=None,epoch=None):
    if arm is None:
        data=read09(CHOSEN26)
        assert data['protocol']==sha09(RUN26)
        arm=data['best']
    if arm=='base':return load25()
    history=history26(arm);step=history['choice']if epoch is None else history['history'][epoch-1]
    w,h,_=new_model26(arm)
    state=load_file(str(TRAIN26/arm/step['file']))
    assert set(state)==set(delta26(w,h))
    h.load_state_dict({k[5:]:v for k,v in state.items()if k.startswith('head.')})
    gaps=w.net.load_state_dict({k:v for k,v in state.items()if not k.startswith('head.')},strict=False)
    assert not gaps.unexpected_keys
    check=delta26(w,h)
    assert all(torch.equal(v,check[k])for k,v in state.items())
    return w,h.eval()
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k in ARMS26:fit26(k)
        elif k=='choose':decision26()
        else:raise ValueError(k)
