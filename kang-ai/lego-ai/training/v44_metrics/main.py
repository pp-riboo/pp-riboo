import os,sys,shutil,json,getpass,subprocess,argparse,tempfile,time,traceback,re
from pathlib import Path
from datetime import timedelta
HERE=Path(__file__).resolve().parent
from archive import *
from paired import load_targets,SHA
from scoring import split_stages,review_previous
from validation import fixed_validation,validation_info
from diagnostics import training_probe,probe_info
ROOT=Path.home()/'lego-ai'
BASE=ROOT/'results/v44_metrics'
GIB=1<<30
UUID='GPU-4ca69042-f302-5514-3c1d-9d5035f5e481'
def inventory():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    cards={}
    for line in out.strip().splitlines():
        i,u,n,free,util=[x.strip() for x in line.split(',')]
        if i in ('0','1'):
            require('RTX A5000' in n and u.startswith('GPU-'),'Expected ceprj2 RTX A5000 cards')
            cards[int(i)]=dict(uuid=u,free=int(free),name=n)
            print('[PHYSICAL GPU]',line,flush=True)
    require(set(cards)=={0,1} and cards[1]['uuid']==UUID and cards[0]['uuid']!=UUID,'ceprj2 GPU layout mismatch')
    return cards

def load(path):
    import torch
    return torch.load(path,map_location='cpu',weights_only=True)

def own_lock():
    import fcntl
    BASE.mkdir(exist_ok=True,parents=True)
    lock=(ROOT/'results/v32_full_training.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another LEGO training job is already active.')
    return lock

def paths():
    return ROOT/'transfer'/EXTRA

def settings(data,plans):
    sig=hashlib.sha256()
    for f in sorted(HERE.glob('*.py'))+[HERE/'groups.json']:
        sig.update(f.read_bytes())
    summary=exposure(data,plans)
    summary.pop('stage_visits')
    return dict(experiment="v44_metrics",diagnostic_probe=probe_info(data,training_probe(data,plans)),validation=validation_info(data,fixed_validation(data)),vram_cap=.80,mask_sha256=SHA,normal_weight=1.5,ranking_weight=.4,mask_weight=.35,margin=.6,calibration_stages=sorted(split_stages(data)),seed=42,epochs=100,baseline_threshold=.5,model=MODEL,revision=REV,
                code=sig.hexdigest(),manifest=data.manifest,train_products=sorted(TRAIN),validation_products=sorted(VAL),
                sampling=summary,selection=data.selection,freeze_epochs=3,batch=16,backbone_lr=3e-6,head_lr=.0003)

def worker(rank,init,config,folder,workers,baseline):
    import torch,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from model import Compare,backbone
    from engine import fit,optimizer,criterion,forward
    from bank import Cache
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    require(torch.cuda.device_count()==2 and dist.is_nccl_available(),'Two NVIDIA devices with NCCL required')
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    require('A5000' in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),'Unexpected GPU')
    free,total=torch.cuda.mem_get_info(rank)
    require(free>=6*GIB,'Insufficient free memory')
    limit=min(int(total*.80),free-2*GIB)
    torch.cuda.set_per_process_memory_fraction(limit/total,rank)
    dist.init_process_group('nccl',init_method=init,world_size=2,rank=rank,timeout=timedelta(minutes=15))
    try:
        d=Data(ROOT/'transfer')
        plans=schedule(d,config['seed'],config['epochs'])
        require(settings(d,plans)==config,'Data, code or schedule changed')
        torch.manual_seed(config['seed'])
        d.targets=load_targets(d)
        net=Compare(backbone()).to(device)
        opt=optimizer(net)
        ck=load(folder/'last.pt') if (folder/'last.pt').exists() else None
        if ck:
            require(ck['config']==config,'Settings changed. Keep the original code for this run.')
            net.restore(ck['model'])
            opt.load_state_dict(ck['opt'])
            if not rank:print('[RESUME] completed epochs',len(ck['history']))
        ddp=DDP(net,device_ids=[rank],output_device=rank,broadcast_buffers=False,
                find_unused_parameters=True,gradient_as_bucket_view=True)
        bs=config['batch']//2
        ids=plans[0][rank::2][:bs]
        rgb=torch.from_numpy(np.stack([d.image(d.rows[i][k]+'/rgb.png') for i in ids for k in FIELDS])).view(bs,2,512,512,3).to(device)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            loss=criterion(ddp,rgb,d.rows,ids,d.targets)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            require(float(norm)>0 and torch.isfinite(loss).item(),'Invalid warmup gradient')
            opt.zero_grad(set_to_none=True)
            del loss
        with torch.no_grad():forward(net.eval(),rgb)
        del rgb
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_reserved()
        torch.cuda.empty_cache()
        free,_=torch.cuda.mem_get_info(rank)
        budget=max(0,min(limit,free+torch.cuda.memory_allocated()-2*GIB)-peak-int(1.25*GIB))
        print(f'[WARMUP PASS] GPU {rank} peak {peak/GIB:.2f} GiB, cap {limit/GIB:.2f} GiB')
        ids=sorted({i for plan in plans for i in plan[rank::2]})
        for v in d.val.values():ids+=(v+v[:len(v)%2])[rank::2]
        probe=training_probe(d,plans)
        ids+=probe[rank::2]
        cache=Cache(d,ids,device,budget,workers,rank)
        d.close()
        dist.barrier()
        fit(ddp,opt,d,cache,plans,folder,config,rank,ck,bs,baseline)
    finally:
        dist.destroy_process_group()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','train'])
    p.add_argument('--workers',type=int,choices=range(1,5),default=2)
    a=p.parse_args()
    require(getpass.getuser()=='gpuuser','Expected team account gpuuser')
    cards=inventory()
    os.environ['CUDA_VISIBLE_DEVICES']=','.join(cards[i]['uuid'] for i in (0,1))
    import torch
    from model import backbone
    require(torch.distributed.is_nccl_available(),'NCCL missing')
    extra=paths()
    folder=BASE/'balanced'
    dest=folder/'result.json'
    d=Data(ROOT/'transfer')
    plans=schedule(d)
    config=settings(d,plans)
    require(d.manifest=='ab34120e0035bf7edce47638055a5ac3fc5cea68572a9f8a1582cbecf91f9595','Expected the standalone V4.2 data')
    print('[VALIDATION]',config['validation'],flush=True)
    print('[TRAIN PROBE]',config['diagnostic_probe'],flush=True)
    from plan_check import verify
    verify(d,plans)
    d.close()
    print('[FILTER]',d.selection)
    print('[SAMPLING]',config['sampling'])
    checkdir=BASE/'checks'/d.manifest[:16]
    checkdir.mkdir(parents=True,exist_ok=True)
    if a.action=='check':
        print('[ARCHIVE]',extra,sha(extra))
        with zipfile.ZipFile(extra) as z:require(z.testzip() is None,'New ZIP CRC mismatch')
        backbone()
        write(checkdir/'selection.json',dict(summary=d.selection,stages=d.audit))
        write(checkdir/'exposure.json',exposure(d,plans))
        print('[CHECK PASS] Plans, archives, 100 epochs and offline DINOv3. No training.')
        print('[CHECK JSON]',checkdir/'exposure.json')
        return
    lock=own_lock()
    print('[RUN] V4.4 metrics-only experiment. Resume' if (folder/'last.pt').exists() else '[RUN] Fresh V4.4 metrics-only experiment from pretrained DINOv3, epoch 1',flush=True)
    if dest.exists() and json.loads(dest.read_bytes()).get('status')=='COMPLETE':
        require(json.loads(dest.read_bytes())['config']==config,'Existing result belongs to a different experiment')
        print('[RESULT JSON]',dest)
        return
    require(shutil.disk_usage(ROOT).free>2*GIB,'Keep 2 GiB free for checkpoints')
    folder.mkdir(parents=True,exist_ok=True)
    baseline=review_previous(d,ROOT/'results/v43_binary/balanced/best_predictions.json',folder/'v43_threshold_review.json')
    write(folder/'train_probe.json',[d.rows[i]['sample_id'] for i in training_probe(d,plans)])
    write(folder/'quick_validation.json',{k:[d.rows[i]['sample_id'] for i in ids] for k,ids in fixed_validation(d).items()})
    write(folder/'selection.json',dict(summary=d.selection,stages=d.audit))
    write(folder/'exposure.json',exposure(d,plans))
    try:
        if not dest.exists():write(dest,dict(status='STARTING',config=config))
        print('[OUTPUT]',folder)
        with tempfile.TemporaryDirectory(prefix='ddp_',dir=folder) as tmp:
            init=(Path(tmp)/'sync').resolve().as_uri()
            torch.multiprocessing.spawn(worker,args=(init,config,folder,a.workers,baseline),nprocs=2,join=True)
        require(json.loads(dest.read_bytes())['status']=='COMPLETE','Training incomplete')
    except (Exception,KeyboardInterrupt) as exc:
        traceback.print_exc()
        info=json.loads(dest.read_bytes()) if dest.exists() else {}
        info.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',
                    exception=traceback.format_exc(),checkpoint_available=(folder/'last.pt').is_file())
        write(dest,info)
        raise SystemExit(130 if isinstance(exc,KeyboardInterrupt) else 1)
    finally:
        if dest.exists():print('[RESULT JSON]',dest,flush=True)

if __name__=='__main__':main()
