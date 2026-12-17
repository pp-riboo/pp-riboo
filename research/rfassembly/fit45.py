"""Matched continuation of 39. Check for catastrophic loss on the prior task before any held-out evaluation."""
from curriculum45 import *
from fit35 import digest28,raw28,save_file,load_file,build_net35,deepcopy,seed25
from policy34 import cut33
from time import perf_counter
import json
WEIGHTS45=ROOT45/'model'
INIT45=WEIGHTS45/'setup.json'
LEDGER45=WEIGHTS45/'selection.json'
RELOAD45=WEIGHTS45/'verified.json'
CALIB45=dict(
    calibration_only='Identical pretrained 39 or newly fitted checkpoint, same development goal, query, roll and controls. In addition to unchanged or synthetic-calibrated thresholds, choose the smallest cutoff allowing at most 5 percent of the 260 clean perturbed-pose physical development records to alarm. Apply unchanged to both angles and all evaluation sets. Never use this secondary analysis in the selection score.',
    checks='Disjoint base modules for train, dev and held-out comparisons. Require deterministic reproduction after checkpoint reload. One exposure can appear several times with different requests and pose conditions. Never combine their counts into a sample size for confidence statements.',
    note='A threshold calibrated on provider scans can be inappropriate for drawn CAD. Compare both sources instead of silently selecting the more favorable setting.')
def detail45():
    assert read09(SCHEME44)==scheme44()
    w=basis45()
    return dict(spec=TRAIN45,evaluation=RUBRIC45,calibration=CALIB45,method=stamp39(w),from39=sha09(EXAM39),source=sha09(SCHEME44),
        input={z:sha09(BANK44/(z+'.json'))for z in ['train','dev']},
        scripts=codes24('curriculum45 tally45 fit45 bundles44 state44 observed44 expert35 fit35 batches39 vote39 metric39'))
def agenda45():
    info=schedule_info45()
    schedule=[curriculum45(info,j)for j in range(TRAIN45['epochs'])]
    plan=summary45(schedule,info)
    order=hashlib.sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest()
    return schedule,plan,order
def lock45():
    schedule,summary,order=agenda45()
    rule=dict(protocol=detail45(),schedule=summary,order=order)
    frozen_file(INIT45,rule)
    print('rehearsal',summary,'seed assessment fixed',flush=True)
    return schedule,summary
def calibrate45(outputs,data):
    normal=np.concatenate([outputs[k]['confidence'][1::2,0]for k,v in data.items()if v.source==v.target])
    assert len(normal)==260 and np.isfinite(normal).all()
    c=cut33(normal,.05)
    assert int((normal>=c).sum())<=13
    return c
def score45(net,synthetic,physical,starting_threshold):
    net.eval()
    m=metric39(net,synthetic)
    output=forecast45(net,physical)
    threshold=calibrate45(output,physical)
    now=aggregate45(physical,output,m['cut'])
    stable=aggregate45(physical,output,starting_threshold)
    cal=aggregate45(physical,output,threshold)
    ident=hashlib.sha256()
    for k,d in sorted(output.items()):
        for name,a in sorted(d.items()):ident.update(a.tobytes())
    return dict(real=now,cad=m,merit=value45(now,m),unchanged_cut=stable,predictions=ident.hexdigest(),calibrated=dict(cut=threshold,real=cal))
def print45(record):
    old=record['metrics']
    a=old['calibrated']['real']['perturbed']
    print('dev',record['arm'],record['epoch'],brief45(old),'recal',[round(old['calibrated']['cut'],5),a['pending']['exact'],a['pending']['paired'],a['normal']['false']],record['blocked'],flush=True)
def choice45(history):
    base=history['v39'];entries=[x for arm in TRAIN45['arms']for x in history[arm]]
    merit=lambda k:(k['metrics']['merit'],-k['epoch'])
    valid=[x for x in entries if not x['blocked']]
    picked=max(valid,key=merit)if valid else base
    choices={'v39':base}
    for k in TRAIN45['arms']:
        valid=[x for x in history[k]if not x['blocked']]
        choices[k]=max(valid or history[k],key=merit)
    return dict(pick=picked['arm'],representatives=choices)
def train45():
    if LEDGER45.is_file():verify45();return
    tic=perf_counter()
    init38();seed25(TRAIN45['seed'])
    work,plan=lock45()
    models=TRAIN45['arms']
    total=sum(plan['steps'])
    teacher=shape45()
    first=digest28(teacher)
    cad=load39();physical=dev45()
    ref=basis45()['metrics'];s0=ref['cut']
    initial=score45(teacher,cad,physical,s0)
    assert initial['cad']==ref
    history=dict(v39=dict(arm='v39',signature=first,epoch=0,steps=0,metrics=initial,blocked=[]))
    print45(history['v39'])
    active={k:deepcopy(teacher).requires_grad_(True)for k in models}
    assert all(digest28(m)==first for m in active.values())
    opt={k:torch.optim.AdamW(m.parameters(),lr=TRAIN45['rate'],weight_decay=.018)for k,m in active.items()}
    sch={k:torch.optim.lr_scheduler.OneCycleLR(v,max_lr=TRAIN45['rate'],total_steps=total,pct_start=.12,final_div_factor=14.)for k,v in opt.items()}
    print('CUDA',sum(q.numel()for q in teacher.parameters()),'parameters',total,'updates per branch',round(perf_counter()-tic,1),'s',flush=True)
    step=0
    for i,order in enumerate(work):
        epoch=i+1;running={k:torch.zeros(3,device='cuda')for k in models}
        for net in active.values():net.train()
        count=0;shots=0;observations=Counter()
        for b in stream45(order):
            physical_batch=b.get('physical',False)
            seed=TRAIN45['seed']+23*step+1
            original=teacher45(teacher,b,seed)
            for k,net in active.items():
                optim=opt[k]
                optim.zero_grad(set_to_none=True)
                loss,values=batch45(net,b,k,seed,original)
                loss.backward()
                if step==0:assert all(p.grad is not None for p in net.parameters())
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.15,error_if_nonfinite=True)
                optim.step();sch[k].step();running[k]+=values
                del loss
            step+=1;count+=1
            if physical_batch:shots+=len(b['links'])
            observations['physical'if physical_batch else'replay']+=len(b['area'])
            if step==1 or step%200==0:
                print('learn',epoch,step,total,'loss',[round(float(x[0]/count),5)for x in running.values()],round(perf_counter()-tic,1),'s',flush=True)
        assert shots==plan['physical_views']and count==plan['steps'][i]
        assert digest28(teacher)==first and all(p.grad is None for p in teacher.parameters())
        for k,net in active.items():
            net.eval();dev=score45(net,cad,physical,s0)
            path=WEIGHTS45/('%s-%02d.safetensors'%(k,epoch));state=raw28(net)
            assert digest28(net)!=first
            if not path.exists():save_file(state,str(path))
            else:
                existing=load_file(str(path))
                assert existing.keys()==state.keys() and all(torch.equal(state[t],existing[t])for t in state)
            result=dict(arm=k,epoch=epoch,steps=step,metrics=dev,blocked=qualifies45(initial,dev),physical_frames=shots,
                  observations=dict(observations),signature=digest28(net),parameters=sum(p.numel()for p in net.parameters()),
                  file=path.name,sha=sha09(path),losses=(running[k]/count).tolist())
            frozen_file(path.with_suffix('.json'),result)
            history.setdefault(k,[]).append(result)
            print45(result)
    assert step==total and len({digest28(x)for x in active.values()})==len(models)
    picked=choice45(history)
    frozen_file(LEDGER45,dict(start=sha09(INIT45),history=history,chosen=picked))
    print('retained for study',picked['pick'],'completed',step,'per arm',flush=True)
def verify45():
    assert read09(INIT45)['protocol']==detail45()
    doc=read09(LEDGER45)
    assert doc['start']==sha09(INIT45) and doc['chosen']==choice45(doc['history'])
    for k in TRAIN45['arms']:
        assert len(doc['history'][k])==TRAIN45['epochs']
        for v in doc['history'][k]:
            path=WEIGHTS45/v['file']
            assert sha09(path)==v['sha']and read09(path.with_suffix('.json'))==v
            assert v['blocked']==qualifies45(doc['history']['v39']['metrics'],v['metrics'])
    return doc['chosen']
def load45(spec):
    if spec['arm']=='v39':net=shape45()
    else:
        net=build_net35();file=WEIGHTS45/spec['file']
        assert spec['sha']==sha09(file)
        net.load_state_dict(load_file(str(file)),strict=True)
    assert digest28(net)==spec['signature']
    return net.eval().requires_grad_(False)
def reload45():
    init38();plan=verify45();cad=load39();physical=dev45()
    trials={}
    for name,spec in plan['representatives'].items():
        net=load45(spec)
        repeated=score45(net,cad,physical,plan['representatives']['v39']['metrics']['cad']['cut'])
        assert repeated==spec['metrics']
        trials[name]=spec['signature']
        print('identical',name,brief45(repeated),flush=True)
    frozen_file(RELOAD45,dict(direction=sha09(LEDGER45),snapshots=trials,reproduced=True))
if __name__=='__main__':
    for v in sys.argv[1:]:
        if v=='train':train45()
        elif v=='verify':reload45()
        elif v=='plan':lock45()
        elif v=='reference':
            init38()
            net=shape45()
            m=score45(net,load39(),dev45(),basis45()['metrics']['cut'])
            print45(dict(arm='v39',epoch=0,metrics=m,blocked=[]))
        else:raise ValueError('unknown phase')
