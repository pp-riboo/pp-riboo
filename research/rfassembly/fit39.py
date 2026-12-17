"""Continue a single local verifier with placement, orientation, substitution, paint and removal counterexamples.
Two matched arms test whether learning from the same slot in clean/altered photographs helps.
"""
from batches39 import *
import hashlib,json,sys
from fit35 import seed25,digest28,raw28,save_file,load_file,build_net35,deepcopy
from choose35 import CHOICE35,verify_selected35,SEAL35
from regions35 import REGIONS35
MODEL39=S39/'model'
BEGIN39=MODEL39/'program.json'
LOG39=MODEL39/'checkpoints.json'
RELOAD39=MODEL39/'verified.json'
def parent39():
    verify_selected35()
    entries=read09(CHOICE35)['data']['color']
    return max(['warm','course'],key=lambda s:entries['neighbor-'+s+'-behind']['merit'])
def design39():
    assert regionplan39()==read09(RULE39)
    for z in ['train','dev']:
        assert read09(BASE39/(z+'.json'))['setup']==sha09(RULE39)
    return dict(base=sha09(SEAL35),init=parent39(),ancestry='Continue the better existing two-surface comparator on its original OMR development metric. Compare local-only with the same neighboring-color logic. Never favor a branch using the test set.',
            method=SPEC39,metric=EVALUATION39,old={k:sha09(REGIONS35/(k+'.json'))for k in ['dev','train','extra']},
            input={k:sha09(BASE39/(k+'.json'))for k in ['dev','train']},setup=sha09(RULE39),
            program=codes24('fit39 batches39 metric39 regions39 localize35 expert35 palette35 fit35'),automatic=False)
def rank39(rows):
    baseline=rows['initial']['metrics']
    history=[row for key in SPEC39['compare']for row in rows[key]]
    diagnostic=max(history,key=lambda r:r['metrics']['objective'])
    qualified=[r for r in history if eligible39(baseline,r['metrics'])]
    preferred=max(qualified,key=lambda r:r['metrics']['objective'])if qualified else rows['initial']
    peak={k:max(rows[k],key=lambda r:r['metrics']['objective'])for k in SPEC39['compare']}
    return dict(initial=rows['initial'],promising=preferred,challenger=diagnostic,arms=peak)
def stamp39(row):
    return {k:row[k]for k in ('name','epoch','step','signature')}
def train39():
    if LOG39.exists():readlog39();return
    init38();seed25(SPEC39['seed'])
    agenda=[schedule39(e)for e in range(SPEC39['epochs'])]
    steps_all=[sum(len(item[3])for item in seq)for seq in agenda]
    total=sum(steps_all)
    order=[hashlib.sha256(json.dumps(a).encode()).hexdigest()for a in agenda]
    tic=perf_counter()
    parent=parent39()
    previous=trained35(parent,'behind').requires_grad_(True).eval()
    first=digest28(previous)
    settings=design39()
    frozen_file(BEGIN39,dict(description=settings,initial=first,epoch_steps=steps_all,orders=order,parameters=sum(p.numel()for p in previous.parameters())))
    print('GPU local verifier',parent,'started',total,'steps per arm',flush=True)
    development=load39()
    prior=metric39(previous,development)
    state={'initial':dict(name='initial',signature=first,metrics=prior,epoch=0,step=0)}
    print('before',concise39(prior),round(perf_counter()-tic,1),'s',flush=True)
    models={name:deepcopy(previous)for name in SPEC39['compare']}
    assert all(digest28(v)==first for v in models.values())
    update={k:torch.optim.AdamW(model.parameters(),lr=SPEC39['lr'],weight_decay=.018)for k,model in models.items()}
    scheduler={k:torch.optim.lr_scheduler.OneCycleLR(op,SPEC39['lr'],total_steps=total,pct_start=.12,final_div_factor=14.)for k,op in update.items()}
    number=0;previous_step=0
    for j,schedule in enumerate(agenda):
        epoch=j+1
        losses={k:torch.zeros(8,device='cuda')for k in models}
        for model in models.values():model.train()
        sites=0;positive=0;matched=0
        for batch in stream39(schedule):
            for name,model in models.items():
                torch.cuda.manual_seed(SPEC39['seed']+number*19+59)
                op=update[name];op.zero_grad(set_to_none=True)
                prediction=forward_batch39(model,batch)
                loss,metrics=penalty39(batch,prediction,name=='paired_rank')
                loss.backward()
                if not number:assert all(p.grad is not None for p in model.parameters())
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.15,error_if_nonfinite=True)
                op.step();scheduler[name].step()
                losses[name]+=metrics
                del loss,metrics,prediction
            number+=1
            sites+=len(batch['area']);positive+=batch['positive'].sum()
            if batch.get('matched',False):matched+=len(batch['area'])
            if number==1 or number%300==0:
                print('optimizing',epoch,number,total,[round(float(t[0]/(number-previous_step)),5)for t in losses.values()],int(perf_counter()-tic),'s',flush=True)
        assert matched==read09(BASE39/'train.json')['counts']['slots']
        assert number-previous_step==steps_all[j]
        for name,net in models.items():
            net.eval()
            assessment=metric39(net,development)
            assert digest28(net)!=first
            path=MODEL39/('%s-%02d.safetensors'%(name,epoch));values=raw28(net)
            if not path.exists():save_file(values,str(path))
            else:
                existing=load_file(str(path))
                assert set(values)==set(existing)and all(torch.equal(existing[k],v)for k,v in values.items())
            row=dict(name=name,epoch=epoch,step=number,metrics=assessment,weights=path.name,signature=digest28(net),sha=sha09(path),
                samples=sites,matched=matched,positive=int(positive),losses=(losses[name]/steps_all[j]).cpu().tolist())
            frozen_file(path.with_suffix('.json'),row)
            state.setdefault(name,[]).append(row)
            print('development',name,epoch,concise39(assessment),int(perf_counter()-tic),'s',flush=True)
        previous_step=number
    assert number==total and state['ordinary'][-1]['signature']!=state['paired_rank'][-1]['signature']
    optimum=rank39(state)
    frozen_file(LOG39,dict(start=sha09(BEGIN39),sessions=state,chosen=optimum))
    print('result',[(k,v['name'],v['epoch'])for k,v in optimum.items()if k!='arms'],flush=True)
def readlog39():
    p=read09(LOG39);doc=read09(BEGIN39)
    assert p['start']==sha09(BEGIN39)and doc['description']==design39()
    assert p['chosen']==rank39(p['sessions'])
    for k in SPEC39['compare']:
        assert len(p['sessions'][k])==SPEC39['epochs']
        for row in p['sessions'][k]:
            file=MODEL39/row['weights']
            assert sha09(file)==row['sha']and read09(file.with_suffix('.json'))==row
    return p
def recover39(row):
    if row['name']=='initial':net=trained35(parent39(),'behind')
    else:
        net=build_net35()
        path=MODEL39/row['weights']
        assert row['sha']==sha09(path)
        net.load_state_dict(load_file(str(path)),strict=True)
    assert row['signature']==digest28(net)
    return net.eval().requires_grad_(False)
def options39():
    q=readlog39()['chosen']
    ans={'initial':q['initial'],**q['arms']}
    if q['promising']not in ans.values():ans['retained']=q['promising']
    return ans
def validate39():
    init38()
    labels=load39()
    signatures={}
    for k,v in options39().items():
        net=recover39(v)
        repeated=metric39(net,labels)
        assert repeated==v['metrics'],k
        signatures[k]=stamp39(v)
        print('verified reload',k,v['epoch'],concise39(repeated),flush=True)
    frozen_file(RELOAD39,dict(history=sha09(LOG39),roles=signatures,bitwise_scores=True))
if __name__=='__main__':
    for cmd in sys.argv[1:]:
        if cmd=='train':train39()
        elif cmd=='verify':validate39()
        else:raise ValueError('unknown training mode')
