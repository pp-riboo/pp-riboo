import math,time
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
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
    ys=[];es=[];pred=[];binary=[];all_rows=[];masks=[];prob=[];total=0.
    for b in loader:
        out,loss=forward(net,b,device,w)
        total+=float(loss)*len(b['id'])
        ys.extend(b['y'].tolist());es.extend(b['error'].tolist())
        pred.extend(out['logits'].argmax(1).tolist())
        binary.extend((out['binary']>=0).long().tolist())
        masks.append(b['mask'].numpy()>0)
        prob.append(out['loc'].sigmoid().cpu().numpy())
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
    report['selection']=.5*(report['four']['macro_f1']+loc['union']['mean_iou'])
    predictions=[dict(sample_id=uid,label=LABELS[y[i]] if full[i] else None,prediction=LABELS[p[i]],
                      binary_prediction=int(z[i]),peak_xy=[int(peak[i]%32),int(peak[i]//32)],
                      union_iou=float(iou[i,0]) if err[i] else None) for i,uid in enumerate(all_rows)]
    return report,predictions

def loader(ds,a,order=None):
    # An explicit generator keeps data-loader seed draws separate from model dropout.
    if order is not None:ds=Subset(ds,order)
    return DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=True,
                      generator=torch.Generator().manual_seed(a.seed),persistent_workers=False)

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
    for module in [*net.encoder.layer[-net.blocks:],net.location,net.classify]:
        g=sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None)
        require(float(g)>0 and math.isfinite(float(g)),'No gradient '+type(module).__name__)
    optimizer_step(net,opt)
    require(torch.equal(a,frozen) and not torch.equal(c,tail),'Trainability mismatch')
    print('[SMOKE PASS] loss %.4f, frozen prefix unchanged, suffix updated, peak %.2f GiB'%
          (float(loss.detach()),torch.cuda.max_memory_allocated()/2**30))

def train(net,opt,train_ds,val_ds,device,w,a,folder,config):
    folder.mkdir(parents=True,exist_ok=True)
    last=folder/'last.pt'; best=folder/'best.pt'
    if (folder/'completed.json').exists():
        print('Completed run:',folder);return
    n=len(train_ds)
    start=0; offset=0; best_score=-1.; stale=0; history=[]; cumulative=0.;updates=0
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        require(ck['config']==config,'Checkpoint settings changed')
        net.restore(ck['model']);opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['cpu_rng']);torch.cuda.set_rng_state(ck['cuda_rng'],device)
        start,offset,stale,history,cumulative,updates=[ck[k] for k in ('epoch','offset','stale','history','cumulative','updates')]
        best_score=ck['best_score']
        require(best.exists() or best_score<0,'Missing best.pt')
        print('[RESUME]',start+1,offset,updates,flush=True)
        del ck
    write(folder/'config.json',config)
    def snapshot(epoch,at,cum):
        rec=dict(config=config,model=net.delta(),opt=opt.state_dict(),epoch=epoch,offset=at,
                 best_score=best_score,history=history,stale=stale,cumulative=cum,updates=updates,
                 cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device))
        atomic(last,lambda f:torch.save(rec,f))
    steps=math.ceil(n/(a.batch_size*a.accum))
    planned=steps*a.epochs
    warm=max(1,int(planned*.05))
    for epoch in range(start,a.epochs):
        if stale>=a.patience:break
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
        history.append(entry)
        if stats['selection']>best_score:
            best_score=stats['selection'];stale=0
            atomic(best,lambda f:torch.save(dict(config=config,model=net.delta(),entry=entry),f))
            write(folder/'best_predictions.json',rows)
        else:stale+=1
        write(folder/'epochs.json',history)
        print('[VAL]',epoch+1,'macro F1 %.4f, false normal %.4f, patch IoU %.4f, peak hit %.4f, best %.4f'%(
            stats['four']['macro_f1'],stats['four']['false_normal_rate'],stats['location']['union']['mean_iou'],
            stats['location']['peak_hit'],best_score),flush=True)
        cumulative=0.;offset=0
        snapshot(epoch+1,0,0.)
    result=dict(status='PASS',epochs_completed=len(history),updates=updates,
                best=max(history,key=lambda h:h['validation']['selection']),config=config)
    write(folder/'completed.json',result)
    print('[TRAIN PASS]',folder,'best epoch',result['best']['epoch'],flush=True)
