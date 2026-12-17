import time,math
from validation import KEYS,TOP_K,PERIOD,fixed_validation,validation_info,rank_key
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

from paired import triplet_indices
from scoring import assess,describe,split_stages,selection_detail
import numpy as np

def criterion(net,x,rows,ids,targets):
    pairs=triplet_indices(rows,ids)
    a,b=zip(*pairs)
    x=torch.cat((x[list(a)],x[list(b),1:]),1)
    masks=torch.from_numpy(np.stack([targets[ids[i]] for i in b]).astype(np.float32)).to(x.device)
    flip=torch.rand(len(pairs),1,1,device=x.device)<.5
    x=torch.where(flip[...,None,None],x.flip(3),x)
    masks=torch.where(flip,masks.flip(2),masks)
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        logits,patches=net(x,aux=True)
    logits=logits.float().view(-1,2)
    normal,error=logits.unbind(1)
    # Class weighting and within-view ranking penalize confident false positives.
    binary=(1.5*F.softplus(normal)+F.softplus(-error)).mean()/2.5
    ranking=F.softplus(.6+normal-error).mean()
    patch=patches.float().view(-1,2,32,32)
    pos=(masks/16).clamp(max=1)
    pos_loss=(F.softplus(-patch[:,1])*pos).sum((1,2))/pos.sum((1,2)).clamp_min(1)
    bg=1-pos
    bg_loss=(F.softplus(patch[:,1])*bg).sum((1,2))/bg.sum((1,2)).clamp_min(1)
    loc=(pos_loss.mean()+bg_loss.mean()+F.softplus(patch[:,0]).mean())/3
    return binary+.4*ranking+.35*loc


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

def selection(net,cache,d,bs,rank,subset=None):
    preds={}
    for key in KEYS:
        preds[key]=evaluate(net,cache,(subset if subset is not None else d.val)[key],bs,rank)
    return preds,assess(d,preds)

def prediction_file(d,preds,threshold):
    cal=split_stages(d)
    return [dict(sample_id=d.rows[i]['sample_id'],actual=d.rows[i]['binary_label'],error_probability=p,
                 threshold=threshold,calibration=d.rows[i]['stage'] in cal,
                 prediction='error' if p>=threshold else 'normal') for i,p in preds]

def save(path,obj):
    atomic(path,lambda f:torch.save(obj,f))

def fit(ddp,opt,d,cache,plans,folder,config,rank,ck,bs,baseline=None):
    net=ddp.module
    hist=ck['history'] if ck else []
    best=ck['best'] if ck else None
    best_model=ck['best_model'] if ck and not rank else None
    shortlist=ck['shortlist'] if ck else []
    quick=fixed_validation(d,config['seed'])
    require(validation_info(d,quick)==config['validation'],'Changed validation subset')
    candidates=folder/'candidates'
    if not rank:candidates.mkdir(exist_ok=True)
    result=folder/'result.json'
    def report(status,**extra):
        write(result,dict(status=status,config=config,history=hist,best=best,threshold=best["threshold"] if best else None,
            quick_candidates=shortlist,selection='Full passes only. Threshold fitted on separate stages. Minimize max(FPR,FNR)+0.25*(FPR+FNR) on selection stages, then maximize macro F1.',
            **extra))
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
            loss=criterion(ddp,cache.get(ix),d.rows,ix,d.targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if not rank and j==0:print(f'[TRAIN] {epoch}/{len(plans)} fine_tune={net.tune}',flush=True)
        avg=torch.stack(losses).mean()
        dist.all_reduce(avg)
        loss_value=float(avg)/2
        train_end=time.monotonic()
        full=(epoch%PERIOD==0)
        pred,metric=selection(net,cache,d,bs,rank,None if full else quick)
        end=time.monotonic()
        entry=dict(epoch=epoch,loss=loss_value,seconds=round(end-start,2),train_seconds=round(train_end-start,2),
                   validation_seconds=round(end-train_end,2),validation='full' if full else 'quick',
                   validation_pairs=sum(map(len,pred.values())),**metric)
        hist.append(entry)
        improved=full and (not best or rank_key(entry)>rank_key(best))
        if improved:best=entry
        if not rank:
            model=net.delta()
            if improved:best_model=model
            if not full and (len(shortlist)<TOP_K or rank_key(entry)>rank_key(shortlist[-1])):
                # Never overwrite a candidate referenced by the last committed checkpoint.
                slot=min(set(range(TOP_K+1))-{x['slot'] for x in shortlist})
                record=dict(slot=slot,epoch=epoch,macro_f1=entry["macro_f1"],false_normal=entry["false_normal"],false_alarm=entry["false_alarm"])
                save(candidates/f'quick_{slot}.pt',dict(config=config,entry=entry,model=model))
                shortlist=sorted(shortlist+[record],key=rank_key,reverse=True)[:TOP_K]
            save(folder/'last.pt',dict(config=config,history=hist,model=model,opt=opt.state_dict(),
                 best=best,best_model=best_model,shortlist=shortlist))
            if improved:
                save(folder/'best.pt',dict(config=config,entry=best,model=best_model,threshold=best['threshold']))
                write(folder/'best_predictions.json',prediction_file(d,sum(pred.values(),[]),best['threshold']))
            report('RUNNING')
            prev=('F1 %.4f @ %d'%(best['macro_f1'],best['epoch'])) if best else 'pending'
            print('[VAL %s %d] %d/%d threshold %.2f selection n=%d loss %.4f acc %.2f%% macro F1 %.4f missed %.2f%% false alarm %.2f%% full best %s (train %.1fs val %.1fs)'%(
                entry['validation'].upper(),entry['validation_pairs'],epoch,len(plans),entry['threshold'],entry['pairs'],entry['loss'],100*entry['accuracy'],
                entry['macro_f1'],100*entry['false_normal'],100*entry['false_alarm'],prev,
                entry['train_seconds'],entry['validation_seconds']),flush=True)
        dist.barrier()
    state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    shortlist=state['shortlist']
    best=state['best']
    require(best is not None and state['best_model'] is not None,'Missing full checkpoint')
    best_model=state['best_model']
    net.restore(best_model)
    pred,score=selection(net,cache,d,bs,rank)
    checks=[]
    for item in shortlist:
        snap=torch.load(candidates/f"quick_{item['slot']}.pt",map_location='cpu',weights_only=True)
        epoch=item['epoch']
        require(snap['config']==config and snap['entry']==hist[epoch-1],'Candidate checkpoint mismatch')
        net.restore(snap['model'])
        current,metric=selection(net,cache,d,bs,rank)
        trial=dict(epoch=epoch,loss=snap['entry']['loss'],validation='full_rescore',
                   validation_pairs=sum(map(len,current.values())),**metric)
        checks.append(trial)
        if not rank:print(f"[RESCORE FULL] epoch {epoch} macro F1 {trial['macro_f1']:.4f}",flush=True)
        if rank_key(trial)>rank_key(best):
            best,best_model,pred,score=trial,snap['model'],current,metric
    net.restore(best_model)
    extra=evaluate(net,cache,d.val['sub'],bs,rank)
    if not rank:
        save(folder/'best.pt',dict(config=config,entry=best,model=best_model,threshold=best['threshold']))
        write(folder/'best_predictions.json',prediction_file(d,sum(pred.values(),[]),best['threshold']))
        write(folder/'sub_predictions.json',prediction_file(d,extra,best['threshold']))
        t=best['threshold']
        report('COMPLETE',restored_score=score,full_rescores=checks,v43_threshold_review=baseline,
               selection_pooled=selection_detail(d,pred,t),base=describe(d.rows,pred['base'],t),
               sub=describe(d.rows,extra,t),modern_validation={k:describe(d.rows,pred[k],t) for k in sorted(HOLD)},
               combined=describe(d.rows,sum(pred.values(),[])+extra,t))
        print('[BEST]',folder/'best.pt','epoch',best['epoch'],flush=True)
    dist.barrier()

