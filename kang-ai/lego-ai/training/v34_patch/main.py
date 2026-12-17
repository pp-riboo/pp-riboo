"""Train the patch detector. All server operations must be explicitly started."""
import argparse,os,sys,json,shutil,hashlib
import traceback
from archive import Data,LABELS,require,write
from runtime import ZIP,BASE,check_host,gpu,signature,own_lock

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check','smoke','train'])
    p.add_argument('--shared',action='store_true',default=os.getenv('ALLOW_SHARED_GPU')=='1')
    p.add_argument('--batch-size',type=int,choices=(1,2,4,8,16),default=4)
    p.add_argument('--accum',type=int,default=4)
    p.add_argument('--blocks',type=int,choices=(1,2,3,4),default=2)
    p.add_argument('--workers',type=int,choices=(0,1,2,3,4),default=2,help="PNG decoding threads, use 0 for serial reads")
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--backbone-lr',type=float,default=5e-6)
    p.add_argument('--head-lr',type=float,default=3e-4)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    require(min(a.epochs,a.accum)>0 and 0<a.backbone_lr<1 and 0<a.head_lr<1,'Check training settings')
    check_host()
    if a.mode=='check':os.environ['CUDA_VISIBLE_DEVICES']=''
    lock=own_lock()
    if a.mode!='train':
        execute(a,None,None)
        return
    settings={k:v for k,v in vars(a).items() if k not in ('mode','workers','shared')}
    config=dict(settings=settings,signature=signature(),labels=list(LABELS),
                mask_order=['correction','expected','actual'],threshold=.5)
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
    folder=BASE/key
    folder.mkdir(exist_ok=True,parents=True)
    dest=folder/'result.json'
    print('[RESULTS]',folder,flush=True)
    if (folder/'completed.json').is_file() and dest.is_file() and json.loads(dest.read_bytes()).get('status')=='PASS':
        print('Already completed.')
        print('[RESULT JSON]',dest.resolve(),flush=True)
        return
    try:
        require(shutil.disk_usage(BASE).free>2*1024**3,'Keep at least 2 GiB free for checkpoints')
        execute(a,folder,config)
    except (Exception,KeyboardInterrupt) as exc:
        traceback.print_exc()
        result=json.loads(dest.read_bytes()) if dest.is_file() else dict(config=config,epochs_completed=0)
        result.update(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',
                      exception=traceback.format_exc(),checkpoint_available=(folder/'last.pt').is_file())
        write(dest,result)
        raise SystemExit(130 if isinstance(exc,KeyboardInterrupt) else 1)
    finally:
        if dest.is_file():print('[RESULT JSON]',dest.resolve(),flush=True)

def execute(a,folder,config):
    data=Data(ZIP)
    import torch,transformers
    from pairs import Pairs,validate
    from model import Detector,backbone
    import engine
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    known=validate(data)
    print('[ENV]',sys.version.split()[0],torch.__version__,transformers.__version__,flush=True)
    print('[DATA] 237 train stages (4407 type, 4852 binary); 75 validation stages (1107 type, 1246 binary)')
    require(transformers.__version__.split('.')[:2]==['4','57'],'Expected existing transformers 4.57.x')
    train=Pairs(ZIP,data,data.tr2,known)
    val=Pairs(ZIP,data,data.va2,known)
    smoke_ids=[next(i for i in data.tr2 if i in known and data.rows[i]['label']==name) for name in LABELS]
    smoke=Pairs(ZIP,data,smoke_ids,known)
    if a.mode=='check':
        print(json.dumps(data.summary,indent=2))
        for i in range(4):smoke[i]
        val[0];val[len(val)-1]
        net=Detector(backbone(),a.blocks)
        print('[DINO CACHE PASS] trainable parameters',sum(p.numel() for p in net.parameters() if p.requires_grad))
        gpu(a.shared,False)
        print('[CHECK PASS] No training. Use smoke to test forward and backward.')
        return
    if config is not None:config['dataset']=data.summary
    device=gpu(a.shared)
    torch.manual_seed(a.seed)
    net=Detector(backbone(),a.blocks).to(device)
    opt=engine.groups(net,a)
    w=engine.weights(data,device)
    print('[CUDA] GPU 1 -> cuda:0, BF16, trainable parameters',sum(p.numel() for p in net.parameters() if p.requires_grad))
    if a.mode=='smoke':
        batch=torch.utils.data.default_collate([smoke[i] for i in range(min(4,a.batch_size))])
        engine.smoke(net,opt,batch,device,w)
    else:
        engine.train(net,opt,train,val,device,w,a,folder,config)

if __name__=='__main__':main()
