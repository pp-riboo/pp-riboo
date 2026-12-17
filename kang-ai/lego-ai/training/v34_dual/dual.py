"""Resume the existing V3.4 job on the two authorized ceprj2 cards."""
import os,sys,shutil,json,getpass,subprocess,argparse,tempfile,time,traceback,re
from pathlib import Path
from datetime import timedelta
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v34_patch'))
import runtime
from archive import require,atomic,write,sha,Data,LABELS
ROOT=runtime.ROOT
GIB=1<<30

def inventory():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    cards={}
    for line in out.strip().splitlines():
        i,u,n,free,util=[x.strip() for x in line.split(',')]
        if i in ('0','1'):
            require('RTX A5000' in n and u.startswith('GPU-'),'Expected ceprj2 RTX A5000 cards')
            cards[int(i)]=dict(uuid=u,free=int(free),name=n)
            print('[PHYSICAL GPU]',line,flush=True)
    require(set(cards)=={0,1} and cards[1]['uuid']==runtime.UUID and cards[0]['uuid']!=runtime.UUID,'ceprj2 GPU layout mismatch')
    return cards

def load(path):
    import torch
    return torch.load(path,map_location='cpu',weights_only=True)

def inspect(folder):
    from core import verify_position
    from engine import accuracy_key,joint_key
    ck=load(folder/'last.pt')
    cfg=ck['config'];s=cfg['settings']
    require(cfg['signature']==runtime.signature(),'Wrong V3.4 code, cache or dataset signature')
    require(s['batch_size']*s['accum']==16 and s['epochs']==100 and cfg['labels']==list(LABELS),'Expected 100-epoch V3.4 run with batch 16')
    verify_position(ck,4852)
    if ck['history']:
        for name,key in [('best.pt',accuracy_key),('best_joint.pt',joint_key)]:
            best=load(folder/name)
            require(best['config']==cfg and best['entry']==max(ck['history'],key=key),'Best and last differ. Avoid switching during validation saves. Recheck after [VAL].')
        require(len(json.loads((folder/'best_predictions.json').read_bytes()))==1246,'Incomplete predictions')
    print('[CHECKPOINT]',folder/'last.pt','completed epochs',ck['epoch'],'offset',ck['offset'],'updates',ck['updates'],flush=True)
    return ck['updates'],ck['config']

def migrate(source,folder):
    if (folder/'last.pt').is_file():
        n,config=inspect(folder)
        require((folder/'origin.json').is_file(),'Unknown checkpoint source')
        return config
    n,config=inspect(source)
    require(n<30400,'Original job has already trained 100 epochs')
    folder.mkdir(exist_ok=True,parents=True)
    for name in ('best.pt','best_joint.pt','best_predictions.json','last.pt'):
        path=source/name
        if not path.exists() and name!='last.pt':continue
        if name=='last.pt':
            write(folder/'origin.json',dict(source=str(source),updates=n,sha256=sha(path)))
            write(folder/'config.json',config)
        with path.open('rb') as inp:atomic(folder/name,lambda f:shutil.copyfileobj(inp,f,4<<20))
    require(sha(folder/'last.pt')==sha(source/'last.pt'),'Copy mismatch')
    return config

def worker(rank,init,a,folder):
    import torch,torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import default_collate
    from pairs import Pairs,validate
    from model import Detector,backbone
    from engine import groups,weights,forward
    from core import fit,step_forward
    from bank import make_readers
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    require(torch.cuda.device_count()==2 and dist.is_nccl_available(),'Two CUDA devices and NCCL required')
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    require('A5000' in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),'Device or BF16 mismatch')
    free,total=torch.cuda.mem_get_info(rank)
    require(free>=6*GIB,'Free GPU memory below 6 GiB')
    limit=min(int(total*.40),free-2*GIB)
    torch.cuda.set_per_process_memory_fraction(limit/total,rank)
    dist.init_process_group('nccl',init_method=init,world_size=2,rank=rank,timeout=timedelta(minutes=15))
    try:
        cfg=json.loads((folder/'config.json').read_bytes())
        ck=load(folder/'last.pt')
        require(cfg==ck['config'],'Settings changed')
        s=argparse.Namespace(**cfg['settings'])
        data=Data(runtime.ZIP)
        require(data.summary==cfg['dataset'],'Data mismatch')
        known=validate(data)
        train=Pairs(runtime.ZIP,data,data.tr2,known)
        val=Pairs(runtime.ZIP,data,data.va2,known)
        torch.manual_seed(s.seed)
        net=Detector(backbone(),s.blocks)
        net.restore(ck['model'])
        net.to(device)
        opt=groups(net,s);opt.load_state_dict(ck['opt'])
        w=weights(data,device)
        ddp=DDP(net,device_ids=[rank],output_device=rank,broadcast_buffers=False,gradient_as_bucket_view=True)
        # Real BF16 backward passes to size the cache. Do not advance optimizer or data position.
        torch.cuda.reset_peak_memory_stats()
        ddp.train()
        for i in range(2):
            b=default_collate([train[j] for j in range(rank*a.micro,(rank+1)*a.micro)])
            loss=step_forward(ddp,b,device,w)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
            require(float(grad)>0 and bool(torch.isfinite(loss)),'Warmup gradient failure')
            opt.zero_grad(set_to_none=True)
            del b,loss,grad
        net.eval()
        with torch.no_grad():
            b=default_collate([val[j] for j in range(a.val_batch)])
            forward(net,b,device,w)
            del b
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_reserved(device)
        torch.cuda.empty_cache()
        free,_=torch.cuda.mem_get_info(rank)
        available=min(limit,free+torch.cuda.memory_allocated()-2*GIB)
        budget=max(0,available-peak-int(1.25*GIB))
        print(f'[WARMUP PASS] GPU {rank} peak reserve {peak/GIB:.2f} GiB, limit {limit/GIB:.2f} GiB',flush=True)
        readers,frames=make_readers(train,val,rank,device,budget,a.workers,a.stream)
        meta=[None,None]
        dist.all_gather_object(meta,dict(physical_gpu=rank,cache_frames=frames,warmup_peak_gib=round(peak/GIB,2),
                allocator_limit_gib=round(limit/GIB,2),validation_batch=a.val_batch))
        fit(ddp,opt,readers,len(train),len(val),device,w,a,folder,ck,meta)
    finally:
        dist.destroy_process_group()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','train'])
    p.add_argument('--source',default='7aa5031b1894')
    p.add_argument('--micro',type=int,choices=(4,8),default=8)
    p.add_argument('--val-batch',type=int,choices=(4,8,16),default=16)
    p.add_argument('--workers',type=int,choices=range(0,5),default=2)
    p.add_argument('--stream',action='store_true',help='Disable RGB caching and use the original loader')
    a=p.parse_args()
    require(getpass.getuser()=='gpuuser' and sys.prefix==sys.base_prefix and not os.getenv('CONDA_PREFIX') and not os.getenv('VIRTUAL_ENV'),'Use ceprj2 system Python, team gpuuser')
    require(re.fullmatch(r'[a-f0-9]{12}',a.source),'Expected V3.4 run ID')
    source=runtime.BASE/a.source
    folder=ROOT/'results/v34_dual'/a.source
    require((source/'last.pt').is_file(),'Missing '+str(source/'last.pt')+'; pass --source with the ID printed by V3.4')
    cards=inventory()
    os.environ['CUDA_VISIBLE_DEVICES']=','.join(cards[r]['uuid'] for r in (0,1))
    import torch,transformers
    require(torch.distributed.is_nccl_available(),'NCCL unavailable')
    require(transformers.__version__.split('.')[:2]==['4','57'],'Expected existing Transformers 4.57.x')
    if a.action=='check':
        inspect(folder if (folder/'last.pt').exists() else source)
        print('[CHECK PASS] CPU only. No job changed. Stop the single GPU trainer before running train.')
        return
    lock=runtime.own_lock()
    dest=folder/'result.json'
    if (folder/'completed.json').exists() and dest.exists():
        print('Already complete.');print('[RESULT JSON]',dest);return
    require(min(c['free'] for c in cards.values())>=6144,'Insufficient VRAM on a device')
    require(shutil.disk_usage(ROOT).free>=2*GIB,'Keep 2 GiB free for checkpoints')
    folder.mkdir(parents=True,exist_ok=True)
    print('[OUTPUT]',folder,flush=True)
    try:
        config=migrate(source,folder)
        if not dest.exists():write(dest,dict(status='STARTING',config=config,source=str(source)))
        with tempfile.TemporaryDirectory(prefix='ddp_',dir=folder) as tmp:
            init=(Path(tmp)/'sync').resolve().as_uri()
            torch.multiprocessing.spawn(worker,args=(init,a,folder),nprocs=2,join=True)
        require((folder/'completed.json').is_file(),'DDP workers did not finish')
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
