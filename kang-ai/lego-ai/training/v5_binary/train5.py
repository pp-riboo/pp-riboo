"""V5.01 paired CAD comparison. Production runs exactly two NCCL workers."""
import argparse, os, sys, tempfile, traceback, time, subprocess, shutil
from datetime import timedelta
from data5 import *
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from model5 import Compare,backbone,MODEL,REV

ROOT=Path.home()/'lego-ai'
DATA=ROOT/'transfer/lego_v5_all.zip'
BASE=ROOT/'results/v5_binary'
V44=ROOT/'results/v44_binary/balanced/best.pt'
EXPECTED='33b22372dc71306fa38e8764f025db13572a17577e5a548932c484ff5b25b490'
GIB=1<<30
def atomic(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    if path.suffix=='.pt':torch.save(data,tmp)
    else:tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(path)
def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)
def build(checkpoint,local=None):
    require(checkpoint.is_file() and sha(checkpoint.read_bytes())==EXPECTED,'Expected original V4.4 epoch 55 best.pt')
    ck=load(checkpoint)
    require(ck['config']['experiment']=='v44_binary' and ck['config']['model']==MODEL and ck['config']['revision']==REV and ck['entry']['epoch']==55 and ck['threshold']==.47,'V4.4 mismatch')
    net=Compare(backbone(local))
    net.restore(ck['model'])
    return net
def config(bank,bs,epochs=100):
    return dict(experiment='v5_binary',input_order=['aligned_normal_CAD','query'],model=MODEL,revision=REV,
        warm_start=EXPECTED,code=code_hash(),manifest=bank.sha,selection=bank.summary,world=2,seed=42,
        epochs=epochs,matches_per_gpu=bs,global_pairs=bs*4,vram_cap=.80,threshold=.47,
        lr_head=5e-5,lr_encoder=1e-6,ranking=.35,weak_patch=.15,missing_weight=1.25,
        selection_rule='mean product macro F1, then fewer misses, then fewer false alarms')
def optimizer(net,cfg):
    head=[];tail=[]
    for k,p in net.named_parameters():
        if p.requires_grad:(tail if k.startswith('encoder.') else head).append(p)
    return torch.optim.AdamW([dict(params=head,lr=cfg['lr_head']),dict(params=tail,lr=cfg['lr_encoder'])],weight_decay=.04)

def objective(ddp,x,mask,weights,missing,cfg):
    flip=torch.rand(len(x),device=x.device)<.5
    x=torch.where(flip[:,None,None,None,None,None],x.flip(4),x)
    mask=torch.where(flip[:,None,None],mask.flip(2),mask)
    with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        logits,patches=ddp(x,aux=True)
    normal,error=logits.float().view(-1,2).unbind(1)
    emphasis=1+(cfg['missing_weight']-1)*missing.float()
    bce=(F.softplus(normal)+emphasis*F.softplus(-error))/(1+emphasis)
    rank=F.softplus(.6+normal-error)
    pn,pe=patches.float().view(-1,2,32,32).unbind(1)
    # Use the synthetic visibility delta only as weak supervision. Never feed masks to DINO.
    pos=(mask*4).clamp(max=1)
    neg=1-F.max_pool2d(pos.unsqueeze(1),3,stride=1,padding=1).squeeze(1)
    def mean(v,w):return (v*w).sum((1,2))/w.sum((1,2)).clamp_min(1)
    loc=(mean(F.softplus(-pe),pos)+mean(F.softplus(pe),neg)+F.softplus(pn).mean((1,2)))/3
    return ((bce+cfg['ranking']*rank+cfg['weak_patch']*loc)*weights).sum()

def assess(info,probs,threshold):
    require(len(info)==len(probs) and np.isfinite(probs).all(),'Invalid validation scores')
    pred=probs>=threshold
    def measure(ix):
        fp,tp=pred[ix].sum(0).tolist()
        n=len(ix);tn=n-fp;fn=n-tp
        return dict(pairs=2*n,tp=tp,tn=tn,fp=fp,fn=fn,missed=fn/n,false_alarm=fp/n,accuracy=(tp+tn)/(2*n),
                    macro_f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn))
    metrics=measure(list(range(len(pred))))
    by_product={p:measure([i for i,m in enumerate(info) if m['pid']==p]) for p in sorted({m['pid'] for m in info})}
    metrics['product_macro_f1']=float(np.mean([m['macro_f1'] for m in by_product.values()]))
    metrics['by_kind']={k:measure([i for i,m in enumerate(info) if m['kind']==k]) for k in KINDS if any(m['kind']==k for m in info)}
    return metrics,by_product

@torch.no_grad()
def evaluate(net,bank,rank,device,bs,cfg):
    net.eval()
    ids=bank.val
    local=(ids+ids[:len(ids)%2])[rank::2]
    result=[]
    for j in range(0,len(local),bs):
        x,_=bank.batch(local[j:j+bs],device)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            result.append(net(x.flatten(0,1)).float().sigmoid().reshape(-1,2))
    pred=torch.cat(result).contiguous()
    parts=[torch.empty_like(pred) for _ in range(2)]
    dist.all_gather(parts,pred)
    scores=torch.stack(parts,1).reshape(-1,2)[:len(ids)].cpu().numpy()
    metrics,products=assess(bank.yinfo,scores,cfg['threshold'])
    detail=dict(products=products,scores=[dict(match=m['id'],normal=float(s[0]),error=float(s[1])) for m,s in zip(bank.yinfo,scores)])
    return metrics,detail

def key(m):return (m['product_macro_f1'],-m['missed'],-m['false_alarm'])
def worker(rank,init,cfg,folder,path,checkpoint,check,local=None):
    cpu=local is not None
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device=torch.device('cpu' if cpu else 'cuda:'+str(rank))
    if not cpu:
        require(torch.cuda.device_count()==2 and dist.is_nccl_available(),'Two GPUs and NCCL required')
        torch.cuda.set_device(rank)
        require(torch.cuda.is_bf16_supported(),'BF16 unavailable')
        free,total=torch.cuda.mem_get_info(rank)
        cap=min(int(total*cfg['vram_cap']),free-2*GIB)
        require(cap>=5*GIB,'Insufficient free VRAM on GPU '+str(rank))
        torch.cuda.set_per_process_memory_fraction(cap/total,rank)
    dist.init_process_group('gloo' if cpu else 'nccl',rank=rank,world_size=2,init_method=init,timeout=timedelta(minutes=15))
    try:
        bank=Bank(path,allow_preview=cpu)
        require(bank.sha==cfg['manifest'] and cfg['code']==code_hash(),'Data/code changed')
        torch.manual_seed(cfg['seed'])
        net=build(checkpoint,local).to(device)
        opt=optimizer(net,cfg)
        bs=cfg['matches_per_gpu']
        start=1;history=[];best=None;baseline=None
        last=folder/'last.pt'
        if last.exists() and not check:
            ck=load(last)
            require(cfg==ck['config'],'Resume mismatch')
            net.restore(ck['model']);opt.load_state_dict(ck['opt'])
            history=ck['history'];best=ck['best'];baseline=ck['baseline']
            start=len(history)+1
            if not rank:print('[RESUME] next epoch',start,flush=True)
        ddp=DDP(net,device_ids=None if cpu else [rank],broadcast_buffers=False,gradient_as_bucket_view=True)
        if not cpu:torch.cuda.reset_peak_memory_stats(device)
        # Both ranks must pass a real backward and collective before any optimizer update.
        ids,w=next(bank.batches(1,bs,rank,2))
        with zipfile.ZipFile(path) as z:
            xx,yy=zip(*(bank.decode(z,i) for i in ids))
        def loss(x,y,ids,w):
            miss=torch.tensor([bank.items[i]['kind']=='missing' for i in ids],device=device)
            return objective(ddp,x,y,torch.as_tensor(w,device=device,dtype=torch.float32),miss,cfg)
        ddp.train()
        warm=loss(torch.from_numpy(np.stack(xx)).to(device),torch.from_numpy(np.stack(yy)).to(device),ids,w)
        warm.backward()
        active=[p for p in net.parameters() if p.requires_grad]
        require(all(p.grad is not None for p in active),'Unused trainable parameter')
        norm=torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
        witness=torch.stack([norm,net.head[-1].weight.grad.float().sum()])
        parts=[torch.empty_like(witness) for _ in range(2)]
        dist.all_gather(parts,witness)
        require(torch.allclose(*parts) and norm.item()>0,'DDP sync failed')
        opt.zero_grad(set_to_none=True)
        cache=torch.device('cpu')
        if not cpu:
            peak=torch.cuda.max_memory_allocated(device)
            size=len(bank.items)*(4*512*512*3+4096)
            if peak+size+2*GIB<cap:cache=device
            print(f'[GPU {rank}] {torch.cuda.get_device_name(rank)} peak {peak/GIB:.2f} GiB cap {cap/GIB:.2f} GiB cache {cache}',flush=True)
        if check:
            with zipfile.ZipFile(path) as z:
                for i in range(rank,len(bank.items),2):bank.decode(z,i)
            dist.barrier()
            if not rank:print('[CHECK PASS] All samples decoded, two synchronized gradients, zero updates.',flush=True)
            return
        bank.cache(cache)
        dist.barrier()
        def report(state):
            atomic(folder/'result.json',dict(status=state,config=cfg,baseline=baseline,best=best,history=history))
        if baseline is None:
            baseline,_=evaluate(net,bank,rank,device,bs,cfg)
            if not rank:
                print('[V4.4 ON V5 VAL]',baseline,flush=True)
                report('RUNNING')
        for epoch in range(start,cfg['epochs']+1):
            begin=time.monotonic()
            torch.manual_seed(42+epoch*2+rank)
            factor=.1+.9*(1+math.cos(math.pi*(epoch-1)/max(cfg['epochs']-1,1)))/2
            for group,lr in zip(opt.param_groups,[cfg['lr_head'],cfg['lr_encoder']]):group['lr']=factor*lr
            ddp.train()
            total_loss=torch.zeros((),device=device)
            batches=list(bank.batches(epoch,bs,rank,2))
            for j,(ids,w) in enumerate(batches,1):
                opt.zero_grad(set_to_none=True)
                x,y=bank.batch(ids,device)
                l=loss(x,y,ids,w)
                l.backward()
                torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
                opt.step()
                total_loss+=l.detach()
                if rank==0 and (j==1 or j%50==0):print(f'[TRAIN] epoch {epoch} update {j}/{len(batches)}',flush=True)
            dist.all_reduce(total_loss)
            score,detail=evaluate(net,bank,rank,device,bs,cfg)
            entry=dict(epoch=epoch,loss=total_loss.item()/len(batches)/2,seconds=round(time.monotonic()-begin,2),**score)
            history.append(entry)
            if not rank:
                model=net.delta()
                if best is None or key(entry)>key(best):
                    best=entry
                    atomic(folder/'best.pt',dict(config=cfg,entry=entry,threshold=cfg['threshold'],model=model,detail=detail))
                    atomic(folder/'best_predictions.json',detail)
                atomic(last,dict(config=cfg,model=model,opt=opt.state_dict(),history=history,best=best,baseline=baseline))
                report('RUNNING')
                print(f"[VAL] {epoch}/{cfg['epochs']} accuracy {score['accuracy']:.2%} macro F1 {score['macro_f1']:.4f} product F1 {score['product_macro_f1']:.4f} missed {score['missed']:.2%} false_alarm {score['false_alarm']:.2%} best @{best['epoch']} ({entry['seconds']}s)",flush=True)
            dist.barrier()
        saved=load(folder/'best.pt')
        require(saved['config']==cfg,'Wrong best checkpoint')
        net.restore(saved['model'])
        metrics,detail=evaluate(net,bank,rank,device,bs,cfg)
        if not rank:
            require(saved['entry']==best and np.allclose([v['error'] for v in detail['scores']],[v['error'] for v in saved['detail']['scores']],atol=.001),'Best checkpoint did not reproduce')
            atomic(folder/'best_predictions.json',dict(epoch=best['epoch'],metrics=metrics,**detail))
            report('COMPLETE')
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument('action',nargs='?',choices=['check','train'],default='check')
    parser.add_argument('--matches-per-gpu',type=int,choices=range(1,9),default=4)
    args=parser.parse_args()
    check=args.action=='check'
    BASE.mkdir(exist_ok=True,parents=True)
    guard=(ROOT/'results/v32_full_training.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    info=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free','--format=csv,noheader,nounits'],text=True)
    cards={}
    for line in info.splitlines():
        i,uuid,name,free=[s.strip() for s in line.split(',')]
        if i in ('0','1'):
            require(uuid.startswith('GPU-') and 'A5000' in name,'Expected ceprj2 A5000')
            cards[int(i)]=uuid
            print('[PHYSICAL GPU]',line,flush=True)
    require(len(set(cards.values()))==2,'Expected physical GPUs 0 and 1')
    os.environ['CUDA_VISIBLE_DEVICES']=','.join(cards[i] for i in (0,1))
    require(dist.is_nccl_available(),'PyTorch NCCL required')
    bank=Bank(DATA)
    cfg=config(bank,args.matches_per_gpu)
    print('[SPLIT]',{f:dict(s,products=len(s['products'])) for f,s in bank.summary.items()},flush=True)
    require(shutil.disk_usage(BASE).free>2*GIB,'Insufficient checkpoint space')
    folder=BASE/(bank.sha[:12]+'_m'+str(args.matches_per_gpu))
    folder.mkdir(exist_ok=True)
    result=folder/'result.json'
    if not check and result.exists():
        state=json.loads(result.read_bytes())
        require(state['config']==cfg,'Different run configuration')
        if state['status']=='COMPLETE':
            print('[RESULT JSON]',result,flush=True)
            return
    try:
        with tempfile.TemporaryDirectory(dir=BASE) as temp:
            init=(Path(temp)/'sync').resolve().as_uri()
            torch.multiprocessing.spawn(worker,args=(init,cfg,folder,DATA,V44,check),nprocs=2,join=True)
        if not check:require(json.loads(result.read_bytes())['status']=='COMPLETE','Incomplete run')
    except (Exception,KeyboardInterrupt) as exc:
        if not check:
            doc=json.loads(result.read_bytes()) if result.exists() else dict(config=cfg)
            doc.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',exception=traceback.format_exc())
            atomic(result,doc)
        traceback.print_exc()
        raise SystemExit(130 if isinstance(exc,KeyboardInterrupt) else 1)
    finally:
        if not check and result.exists():print('[RESULT JSON]',result,flush=True)

if __name__=='__main__':main()
