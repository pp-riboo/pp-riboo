import math,time,json
import torch
import torch.distributed as dist
from contextlib import nullcontext
from archive import require,atomic,write
from engine import optimizer_step,accuracy_key,joint_key
from metrics import validate

def step_forward(net,b,device,w):
    # Reuse the exact paired augmentation and objective. Avoid per-batch host sync.
    from model import objective
    x,y,e,m=[b[k].to(device,non_blocking=True) for k in ('rgb','y','error','mask')]
    flip=torch.rand(len(y),device=device)<.5
    x=torch.where(flip[:,None,None,None,None],x.flip(3),x)
    m=torch.where(flip[:,None,None,None],m.flip(3),m)
    with torch.autocast('cuda',dtype=torch.bfloat16):out=net(x)
    return objective(out,y,e,m,*w)

def verify_position(ck,n):
    epoch,off=ck['epoch'],ck['offset']
    require(0<=epoch<=ck['config']['settings']['epochs'] and len(ck['history'])==epoch,'Checkpoint epoch')
    require(0<=off<=n and (off==n or off%16==0),'Checkpoint is not on an update boundary')
    require(ck['updates']==math.ceil(n/16)*epoch+math.ceil(off/16),'Checkpoint position mismatch')
    require('opt' in ck and 'model' in ck,'Need a full last.pt file')

def shard(n,epoch,seed,offset,rank):
    order=torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch)).tolist()
    return order[offset+rank::2]

def get_rng(device):
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)

def restore_rng(ck,rank,device):
    if 'rank_rng' in ck:
        r=ck['rank_rng'][rank]
        torch.set_rng_state(r['cpu'])
        if device.type=='cuda':torch.cuda.set_rng_state(r['cuda'],device)
    elif rank==0:
        torch.set_rng_state(ck['cpu_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state(ck['cuda_rng'],device)
    else:
        torch.manual_seed(ck['config']['settings']['seed']+1000003+ck['updates'])

def fit(ddp,opt,readers,n,nval,device,w,a,folder,ck,meta,loss_fn=step_forward,eval_fn=validate):
    rank=dist.get_rank()
    require(dist.get_world_size()==2 and n%2==0 and nval%2==0 and a.micro in (4,8),'Expected two equal shards')
    verify_position(ck,n)
    config=ck['config'];settings=config['settings']
    start,offset,history,cumulative,updates=[ck[k] for k in ('epoch','offset','history','cumulative','updates')]
    original=ck.get('dual_start_update',updates)
    restore_rng(ck,rank,device)
    ck.clear()
    model=ddp.module
    steps=math.ceil(n/16);epochs=settings['epochs'];planned=steps*epochs
    warm=max(1,min(steps*2,int(planned*.05)))
    accum=8//a.micro
    past=[r['seconds'] for r in history if 'pairs_per_second' not in r and r.get('seconds',0)>0]
    baseline=sum(past[-3:])/min(3,len(past)) if past else None
    def snapshot(epoch,at,cum):
        states=[None,None]
        dist.all_gather_object(states,get_rng(device))
        if rank==0:
            rec=dict(config=config,model=model.delta(),opt=opt.state_dict(),epoch=epoch,offset=at,
                 history=history,cumulative=cum,updates=updates,rank_rng=states,dual_start_update=original,
                 cpu_rng=states[0]['cpu'],cuda_rng=states[0]['cuda'])
            atomic(folder/'last.pt',lambda f:torch.save(rec,f))
        dist.barrier()
    def report(status):
        return dict(status=status,config=config,epochs_planned=epochs,epochs_completed=len(history),
                    updates=updates,planned_updates=planned,early_stopping=False,
                    distributed=dict(start_update=original,world_size=2,per_gpu_batch=a.micro,accumulation=accum,
                                     effective_batch=16,devices=meta),
                    selection_rule='best.pt: validation accuracy, then macro F1, then union IoU',
                    joint_rule='best_joint.pt: mean of macro F1 and union IoU',
                    confusion_axes='rows true, columns predicted. Binary order normal, error',
                    best=max(history,key=accuracy_key,default=None),best_joint=max(history,key=joint_key,default=None),
                    latest=history[-1] if history else None,history=history)
    if rank==0:
        print(f'[DDP RESUME] epoch {min(start+1,epochs)}/{epochs}, seen {offset}/{n}, updates {updates}/{planned}, batch {a.micro} x 2 x {accum}',flush=True)
        write(folder/'result.json',report('RUNNING'))
    for epoch in range(start,epochs):
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        t=time.monotonic()
        ddp.train();opt.zero_grad(set_to_none=True)
        order=shard(n,epoch,settings['seed'],offset,rank)
        seen=offset
        buf=torch.zeros((),device=device)
        for j,b in enumerate(readers(order,a.micro,True)):
            if j%accum==0:
                group=min(n-seen,16)
                rate=min((updates+1)/warm,1.)*(.55+.45*math.cos(math.pi*max(0,updates-warm)/max(1,planned-warm)))
                for p,lr in zip(opt.param_groups,(settings['backbone_lr'],settings['head_lr'])):p['lr']=lr*rate
            count=len(b['id'])
            seen+=2*count
            sync=(j+1)%accum==0 or seen==n
            with nullcontext() if sync else ddp.no_sync():
                loss=loss_fn(ddp,b,device,w)
                (loss*(2*count/group)).backward()
            buf.add_(loss.detach()*count)
            if not sync:continue
            optimizer_step(ddp,opt);updates+=1
            if updates%20==0 or seen==n or updates==original+1:
                dist.all_reduce(buf)
                cumulative+=float(buf);buf.zero_()
                require(math.isfinite(cumulative),'Non-finite loss')
                if rank==0:
                    speed=(seen-offset)/max(time.monotonic()-t,1e-6)
                    print(f'[TRAIN] epoch {epoch+1}/{epochs} pairs {seen}/{n} updates {updates} loss {cumulative/seen:.4f} {speed:.1f} pairs/s',flush=True)
            if updates%100==0 or seen==n:snapshot(epoch,seen,cumulative)
        require(seen==n,'Missing training pairs')
        train_seconds=time.monotonic()-t
        stats,rows=eval_fn(model,readers(list(range(nval//2)),a.val_batch,False),device,w)
        peaks=[None,None]
        dist.all_gather_object(peaks,round(torch.cuda.max_memory_allocated(device)/(1<<30),3) if device.type=='cuda' else 0.)
        if rank==0:
            for key,dataset in [('four','four_class'),('binary','binary')]:
                require(stats[key]['samples']==config['dataset'][dataset]['validation']['samples'],'Validation count')
            entry=dict(epoch=epoch+1,train_loss=cumulative/n,updates=updates,validation=stats,
                       seconds=round(time.monotonic()-t,2),train_seconds=round(train_seconds,2),
                       peak_allocated_gib=peaks,resumed_from_pair=offset,pairs_per_second=round((n-offset)/max(train_seconds,1e-6),2))
            if baseline and not offset and entry['seconds']>0:
                entry['vs_previous_epoch_time']=round(baseline/entry['seconds'],3)
                print('[SPEED] previous mean %.1fs / DDP %.1fs = %.2fx, GPU peak allocated GiB %s'%(
                        baseline,entry['seconds'],entry['vs_previous_epoch_time'],peaks),flush=True)
            for dest,key in [('best.pt',accuracy_key),('best_joint.pt',joint_key)]:
                if not history or key(entry)>key(max(history,key=key)):
                    atomic(folder/dest,lambda f:torch.save(dict(config=config,model=model.delta(),entry=entry),f))
                    if dest=='best.pt':write(folder/'best_predictions.json',rows)
            history.append(entry)
        cumulative=0.;offset=0
        snapshot(epoch+1,0,0.)
        if rank==0:
            result=report('RUNNING')
            write(folder/'result.json',result)
            best=result['best']
            print('[VAL] %d/%d accuracy %.2f%%, macro F1 %.4f, false normal %.2f%%, patch IoU %.4f, peak hit %.4f, best %.2f%% @ epoch %d, %.1f s'%(
               epoch+1,epochs,100*stats['four']['accuracy'],stats['four']['macro_f1'],100*stats['four']['false_normal_rate'],
               stats['location']['union']['mean_iou'],stats['location']['peak_hit'],100*accuracy_key(best)[0],best['epoch'],entry['seconds']),flush=True)
        dist.barrier()
    if rank==0:
        require(len(history)==epochs and updates==planned,'Incomplete run')
        result=report('PASS')
        result['best_predictions']=json.loads((folder/'best_predictions.json').read_bytes())
        write(folder/'result.json',result)
        write(folder/'completed.json',dict(status='PASS',updates=updates,epochs_completed=len(history)))
        print('[TRAIN PASS] best accuracy %.2f%% @ epoch %d'%(100*accuracy_key(result['best'])[0],result['best']['epoch']),folder/'best.pt',flush=True)
    dist.barrier()
