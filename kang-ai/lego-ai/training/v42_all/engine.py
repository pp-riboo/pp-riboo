import time,math
import torch
from torch.nn import functional as F
import torch.distributed as dist
from archive import require,atomic,write,HOLD

def optimizer(net):
    tail=[];head=[]
    for k,p in net.named_parameters():
        if p.requires_grad:(tail if k.startswith('encoder.') else head).append(p)
    return torch.optim.AdamW([dict(params=head,lr=3e-4),dict(params=tail,lr=3e-6)],weight_decay=.04)

def forward(net,x):
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        return net(x).float()

def criterion(net,x,rows,ids):
    target=torch.tensor([int(rows[i]['binary_label']=='error') for i in ids],device=x.device,dtype=torch.float)
    return F.binary_cross_entropy_with_logits(forward(net,x),target)

def metrics(rows,preds):
    tn=fp=fn=tp=0
    for i,p in preds:
        require(math.isfinite(p),'Nonfinite prediction')
        if rows[i]['binary_label']=='error':
            if p>=.5:tp+=1
            else:fn+=1
        elif p>=.5:fp+=1
        else:tn+=1
    n=tn+fp+fn+tp
    return dict(pairs=n,accuracy=(tp+tn)/n,macro_f1=tp/max(1,2*tp+fp+fn)+tn/max(1,2*tn+fp+fn),
                false_normal=fn/max(1,fn+tp),false_alarm=fp/max(1,tn+fp),
                balanced_accuracy=.5*(tp/max(1,tp+fn)+tn/max(1,tn+fp)),tn=tn,fp=fp,fn=fn,tp=tp)

def describe(rows,preds):
    m=metrics(rows,preds)
    m['by_angle']={str(a):metrics(rows,v) for a in (1.25,2.5,3.75,5.) if (v:=[x for x in preds if rows[x[0]]['angle']==a])}
    m['miss_by_error']={k:metrics(rows,v)['false_normal'] for k in ('missing','wrong_position','wrong_rotation')
                        if (v:=[x for x in preds if rows[x[0]]['label']==k])}
    return m

@torch.no_grad()
def evaluate(net,cache,ids,bs,rank):
    net.eval()
    require(len(ids)>0,'Empty evaluation split')
    local=(ids+ids[:len(ids)%2])[rank::2]
    values=torch.cat([forward(net,cache.get(local[j:j+bs])).sigmoid() for j in range(0,len(local),bs)])
    parts=[torch.empty_like(values) for _ in range(2)]
    dist.all_gather(parts,values.contiguous())
    pred=torch.stack(parts,dim=1).flatten().tolist()[:len(ids)]
    require(len(ids)==len(pred),'Evaluation size mismatch')
    return list(zip(ids,pred))

def selection(net,cache,d,bs,rank):
    preds={}
    scores={}
    for key in ['base']+sorted(HOLD):
        part=evaluate(net,cache,d.val[key],bs,rank)
        preds[key]=part
        scores['31153' if key=='base' else key]=metrics(d.rows,part)
    means={k:sum(m[k] for m in scores.values())/len(scores) for k in
           ['accuracy','macro_f1','balanced_accuracy','false_normal','false_alarm']}
    return preds,dict(**means,products=scores)

def prediction_file(d,preds):
    return [dict(sample_id=d.rows[i]['sample_id'],actual=d.rows[i]['binary_label'],error_probability=p,
                 prediction='error' if p>=.5 else 'normal') for i,p in preds]

def save(path,obj):
    atomic(path,lambda f:torch.save(obj,f))

def fit(ddp,opt,d,cache,plans,folder,config,rank,ck,bs):
    net=ddp.module
    hist=ck['history'] if ck else []
    best=ck['best'] if ck else None
    best_model=ck['best_model'] if ck else None
    result=folder/'result.json'
    def report(status,**extra):
        write(result,dict(status=status,config=config,history=hist,best=best,threshold=.5,
                          selection='equal product mean macro F1 (31153 base, 31009, 75892), tie break lower mean false_normal',**extra))
    for epoch in range(len(hist)+1,len(plans)+1):
        start=time.monotonic()
        torch.manual_seed(config['seed']+epoch*2+rank)
        net.tune=epoch>config['freeze_epochs']
        ddp.train()
        factor=.1+.9*.5*(1+math.cos(math.pi*max(0,epoch-4)/max(1,len(plans)-4)))
        for g,lr in zip(opt.param_groups,(3e-4,3e-6)):g['lr']=lr*factor
        ids=plans[epoch-1][rank::2]
        losses=[]
        for j in range(0,len(ids),bs):
            ix=ids[j:j+bs]
            opt.zero_grad(set_to_none=True)
            loss=criterion(ddp,cache.get(ix),d.rows,ix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if not rank and j==0:print(f'[TRAIN] {epoch}/{len(plans)} fine_tune={net.tune}',flush=True)
        avg=torch.stack(losses).mean()
        dist.all_reduce(avg)
        pred,metric=selection(net,cache,d,bs,rank)
        entry=dict(epoch=epoch,loss=float(avg)/2,seconds=round(time.monotonic()-start,2),**metric)
        hist.append(entry)
        improved=not best or (entry['macro_f1'],-entry['false_normal'])>(best['macro_f1'],-best['false_normal'])
        if improved:best=entry
        if not rank:
            model=net.delta()
            # Keep the best snapshot in the same atomic resume checkpoint.
            if improved:best_model=model
            save(folder/'last.pt',dict(config=config,history=hist,model=model,opt=opt.state_dict(),best=best,best_model=best_model))
            if improved:
                save(folder/'best.pt',dict(config=config,entry=best,model=best_model))
                write(folder/'best_predictions.json',prediction_file(d,sum(pred.values(),[])))
            report('RUNNING')
            print('[VAL] %d/%d loss %.4f acc %.2f%% macro F1 %.4f missed %.2f%% false alarm %.2f%% best %.4f @ %d (%.1fs)'%(
                epoch,len(plans),entry['loss'],100*entry['accuracy'],entry['macro_f1'],100*entry['false_normal'],
                100*entry['false_alarm'],best['macro_f1'],best['epoch'],entry['seconds']),flush=True)
        dist.barrier()
    state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    net.restore(state['best_model'])
    pred,score=selection(net,cache,d,bs,rank)
    base=pred['base']
    extra=evaluate(net,cache,d.val['sub'],bs,rank)
    if not rank:
        save(folder/'best.pt',dict(config=config,entry=best,model=state['best_model']))
        write(folder/'best_predictions.json',prediction_file(d,sum(pred.values(),[])))
        write(folder/'sub_predictions.json',prediction_file(d,extra))
        report('COMPLETE',restored_score=score,base=describe(d.rows,base),sub=describe(d.rows,extra),
               modern_validation={k:describe(d.rows,pred[k]) for k in sorted(HOLD)},
               combined=describe(d.rows,sum(pred.values(),[])+extra))
        print('[BEST]',folder/'best.pt',flush=True)
    dist.barrier()
