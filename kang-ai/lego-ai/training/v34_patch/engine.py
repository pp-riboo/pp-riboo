import math,time,json
import numpy as np
import torch
from batches import loader
from archive import LABELS,atomic,write,require
from model import objective

def groups(net,a):
    tail=[p for p in net.encoder.parameters() if p.requires_grad]
    heads=[p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('encoder.')]
    return torch.optim.AdamW([dict(params=tail,lr=a.backbone_lr),dict(params=heads,lr=a.head_lr)],weight_decay=.01)

def weights(data,device):
    ids=[LABELS.index(data.rows[i]['label']) for i in data.tr2]
    def inv(y):
        freq=np.bincount(y)
        return torch.tensor(len(y)/(len(freq)*freq),device=device,dtype=torch.float32)
    return inv([LABELS.index(data.four[i]['label']) for i in data.tr4]),inv([int(i!=0) for i in ids])

def forward(net,b,device,w):
    x,y,e,m=[b[k].to(device,non_blocking=True) for k in ('rgb','y','error','mask')]
    if net.training:
        flip=torch.rand(len(y),device=device)<.5
        x=torch.where(flip[:,None,None,None,None],x.flip(3),x)
        m=torch.where(flip[:,None,None,None],m.flip(3),m)
    with torch.autocast('cuda',dtype=torch.bfloat16):out=net(x)
    loss=objective(out,y,e,m,*w)
    require(bool(torch.isfinite(loss)),'Non-finite loss')
    return out,loss

def confusion(y,p,n):
    c=np.zeros((n,n),dtype=np.int64)
    np.add.at(c,(y,p),1)
    den=c.sum(1)+c.sum(0)
    f=np.divide(2*c.diagonal(),den,out=np.zeros(n),where=den>0)
    return dict(samples=len(y),accuracy=float(c.trace()/max(c.sum(),1)),macro_f1=float(f.mean()),
        class_f1=f.tolist(),confusion=c.tolist(),
        false_normal_rate=float(c[1:,0].sum()/max(1,c[1:].sum())),
        false_error_rate=float(c[0,1:].sum()/max(1,c[0].sum())))

@torch.no_grad()
def validate(net,loader,device,w):
    net.eval()
    ys=[];es=[];pred=[];binary=[];all_rows=[];angles=[];probs=[];masks=[];prob=[];total=0.
    for b in loader:
        out,loss=forward(net,b,device,w)
        total+=float(loss)*len(b['id'])
        ys.extend(b['y'].tolist());es.extend(b['error'].tolist())
        probs.extend(out['logits'].softmax(1).tolist())
        pred.extend(out['logits'].argmax(1).tolist())
        binary.extend((out['binary']>=0).long().tolist())
        masks.append(b['mask'].numpy()>0)
        prob.append(out['loc'].sigmoid().cpu().numpy())
        angles.extend(b['angle'].tolist())
        all_rows.extend(b['id'])
    y,e,p,z=map(np.asarray,(ys,es,pred,binary))
    full=y>=0; err=y>0
    gt=np.concatenate(masks)
    scores=np.concatenate(prob)
    seg=scores>=.5
    inter=(seg & gt).sum((2,3))
    union=(seg|gt).sum((2,3))
    iou=inter/np.maximum(union,1)
    peak=scores[:,0].reshape(len(y),-1).argmax(1)
    hit=gt[:,0].reshape(len(y),-1)[np.arange(len(y)),peak]
    loc={}
    for j,k in enumerate(['union','expected','actual']):
        visible=err & gt[:,j].any((1,2))
        loc[k]=dict(visible=int(visible.sum()),mean_iou=float(iou[visible,j].mean()) if visible.any() else None)
    loc['peak_hit']=float(hit[err].mean())
    loc['type_and_peak_correct']=float(((p==y)&hit)[err].mean())
    loc['normal_any_patch_alarm']=float(seg[y==0,0].any((1,2)).mean())
    report=dict(loss=total/len(y),four=confusion(y[full],p[full],4),binary=confusion(e,z,2),location=loc)
    report['four_by_angle']={}
    for deg in sorted(set(angles)):
        idx=full & (np.asarray(angles)==deg)
        if idx.any():report['four_by_angle'][str(deg)]=confusion(y[idx],p[idx],4)
    report['selection']=.5*(report['four']['macro_f1']+loc['union']['mean_iou'])
    predictions=[dict(sample_id=uid,angle=angles[i],label=LABELS[y[i]] if full[i] else None,prediction=LABELS[p[i]],
                      probabilities=[round(v,6) for v in probs[i]],binary_truth=int(e[i]),
                      peak_hit=bool(hit[i]) if err[i] else None,binary_prediction=int(z[i]),peak_xy=[int(peak[i]%32),int(peak[i]//32)],
                      union_iou=float(iou[i,0]) if err[i] else None) for i,uid in enumerate(all_rows)]
    return report,predictions

def optimizer_step(net,opt):
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)

def smoke(net,opt,b,device,w):
    net.train()
    frozen=next(net.encoder.layer[0].parameters())
    tail=next(net.encoder.layer[-1].parameters())
    a=frozen.detach().clone();c=tail.detach().clone()
    out,loss=forward(net,b,device,w)
    require(out['loc'].shape==(len(b['id']),3,32,32),'Mask dimensions')
    loss.backward()
    require(frozen.grad is None,'Frozen block received gradients')
    for module in [*net.encoder.layer[-net.blocks:],net.location,net.classify,net.patch_type]:
        g=sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None)
        require(float(g)>0 and math.isfinite(float(g)),'No gradient '+type(module).__name__)
    optimizer_step(net,opt)
    require(torch.equal(a,frozen) and not torch.equal(c,tail),'Trainability mismatch')
    print('[SMOKE PASS] loss %.4f, frozen prefix unchanged, suffix updated, peak %.2f GiB'%
          (float(loss.detach()),torch.cuda.max_memory_allocated()/2**30))

def accuracy_key(entry):
    v=entry['validation']
    return v['four']['accuracy'],v['four']['macro_f1'],v['location']['union']['mean_iou']

def joint_key(entry):
    return entry['validation']['selection']

def train(net,opt,train_ds,val_ds,device,w,a,folder,config):
    folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt'; best=folder/'best.pt'
    n=len(train_ds)
    joint=folder/'best_joint.pt'
    start=0; offset=0; history=[]; cumulative=0.;updates=0
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        require(ck['config']==config,'Checkpoint settings changed')
        net.restore(ck['model']);opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng'],device)
        start,offset,history,cumulative,updates=[ck[k] for k in ('epoch','offset','history','cumulative','updates')]
        require(not history or (best.exists() and joint.exists()),'Missing best checkpoint')
        print('[RESUME]',start+1,offset,updates,flush=True)
        del ck
    write(folder/'config.json',config)
    def snapshot(epoch,at,cum):
        rec=dict(config=config,model=net.delta(),opt=opt.state_dict(),epoch=epoch,offset=at,
                 history=history,cumulative=cum,updates=updates,
                 cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device))
        atomic(last,lambda f:torch.save(rec,f))
    steps=math.ceil(n/(a.batch_size*a.accum))
    planned=steps*a.epochs
    warm=max(1,min(steps*2,int(planned*.05)))
    def report(status):
        return dict(status=status,config=config,epochs_planned=a.epochs,epochs_completed=len(history),
                    updates=updates,planned_updates=planned,early_stopping=False,
                    selection_rule='best.pt: highest validation four-class accuracy, ties by macro F1 then union IoU',
                    joint_rule='best_joint.pt: mean of validation macro F1 and union IoU',
                    confusion_axes='rows: true, columns: predicted. Binary order: normal, error',
                    best=max(history,key=accuracy_key,default=None),best_joint=max(history,key=joint_key,default=None),
                    latest=history[-1] if history else None,history=history)
    print(f'[PLAN] {a.epochs} epochs, {planned} updates, no early stopping. ZIP readers: {a.workers} threads.',flush=True)
    write(folder/'result.json',report('RUNNING'))
    for epoch in range(start,a.epochs):
        t=time.monotonic()
        net.train();opt.zero_grad(set_to_none=True)
        order=torch.randperm(n,generator=torch.Generator().manual_seed(a.seed+epoch)).tolist()
        seen=offset
        for j,b in enumerate(loader(train_ds,a,order[offset:])):
            if j%a.accum==0:
                group_size=min(n-seen,a.batch_size*a.accum)
                rate=min((updates+1)/warm,1.)*(.55+.45*math.cos(math.pi*max(0,updates-warm)/max(1,planned-warm)))
                for grp,lr in zip(opt.param_groups,(a.backbone_lr,a.head_lr)):grp['lr']=lr*rate
            _,loss=forward(net,b,device,w)
            count=len(b['id'])
            (loss*(count/group_size)).backward()
            seen+=count;cumulative+=float(loss.detach())*count
            if (j+1)%a.accum==0 or seen==n:
                optimizer_step(net,opt);updates+=1
                if updates%100==0 or seen==n:snapshot(epoch,seen,cumulative)
                if updates%20==0 or seen==n or updates==1:
                    print(f'[TRAIN] epoch {epoch+1}/{a.epochs} pairs {seen}/{n} updates {updates} loss {cumulative/seen:.4f}',flush=True)
        stats,rows=validate(net,loader(val_ds,a),device,w)
        for key,dataset in [('four','four_class'),('binary','binary')]:
            require(stats[key]['samples']==config['dataset'][dataset]['validation']['samples'],'Validation count')
        entry=dict(epoch=epoch+1,train_loss=cumulative/n,updates=updates,validation=stats,seconds=round(time.monotonic()-t,2))
        for dest,key in [(best,accuracy_key),(joint,joint_key)]:
            if not history or key(entry)>key(max(history,key=key)):
                atomic(dest,lambda f:torch.save(dict(config=config,model=net.delta(),entry=entry),f))
                if dest==best:write(folder/'best_predictions.json',rows)
        history.append(entry)
        cumulative=0.;offset=0
        snapshot(epoch+1,0,0.)
        result=report('RUNNING')
        write(folder/'result.json',result)
        high=result['best']
        print('[VAL] %d/%d accuracy %.2f%%, macro F1 %.4f, false normal %.2f%%, patch IoU %.4f, peak hit %.4f, best %.2f%% @ epoch %d'%(
            epoch+1,a.epochs,100*stats['four']['accuracy'],stats['four']['macro_f1'],
            100*stats['four']['false_normal_rate'],stats['location']['union']['mean_iou'],
            stats['location']['peak_hit'],100*accuracy_key(high)[0],high['epoch']),flush=True)
    require(len(history)==a.epochs and updates==planned,'Incomplete run')
    result=report('PASS')
    result['best_predictions']=json.loads((folder/'best_predictions.json').read_bytes())
    write(folder/'result.json',result)
    write(folder/'completed.json',dict(status='PASS',updates=updates,epochs_completed=len(history)))
    print('[TRAIN PASS] best accuracy %.2f%% @ epoch %d'%(100*accuracy_key(result['best'])[0],result['best']['epoch']),best,flush=True)
    print('[BEST JOINT] epoch',result['best_joint']['epoch'],joint,flush=True)
