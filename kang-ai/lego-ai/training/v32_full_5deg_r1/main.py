"""Server entry. check is offline and never creates a CUDA context."""
import argparse, json, os, sys, subprocess, shutil
from pathlib import Path
from dataset import Data, RUN, require, sha, write

HERE=Path(__file__).resolve().parent
ROOT=Path.home()/'lego-ai'
UUID='GPU-4ca69042-f302-5514-3c1d-9d5035f5e481'

def gpu_info():
    args=['nvidia-smi','-i','1','--query-gpu=index,uuid,pci.bus_id,name,memory.free,utilization.gpu','--format=csv,noheader,nounits']
    row=subprocess.check_output(args,text=True).strip()
    print('[PHYSICAL GPU]',row,flush=True)
    index,uid,pci,name,free,use=(k.strip() for k in row.split(','))
    require(index=='1' and uid==UUID and pci.lower().endswith(':02:00.0') and 'A5000' in name,'Physical GPU 1 changed. Confirm the department assignment first.')
    jobs=subprocess.check_output(['nvidia-smi','-i','1','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    return dict(uuid=uid,busy=bool(jobs) or float(use)>10,free_mib=int(free))

def check_identity():
    import getpass
    require(getpass.getuser()=='gpuuser','Unexpected account')
    require(sys.prefix==sys.base_prefix and not os.getenv('CONDA_PREFIX') and not os.getenv('VIRTUAL_ENV'),'Use department system Python')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==UUID,'Unexpected device mask')

def main():
    import fcntl
    args=argparse.ArgumentParser()
    args.add_argument('mode',choices=['check','smoke','train'])
    args.add_argument('--batch-size',type=int,choices=[1,2,4,8,16,32],default=4)
    a=args.parse_args()
    check_identity()
    if a.mode=='check':os.environ['CUDA_VISIBLE_DEVICES']=''
    key=__import__('hashlib').sha256(''.join(sha(HERE/n) for n in ['dataset.py','features.py','heads.py','main.py','run.sh']).encode()).hexdigest()[:12]
    root=ROOT/'results'/('v32_full_5deg_'+key)
    root.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/'results/v32_full_training.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    data=Data(ROOT/'transfer'/(RUN+'.zip'))
    print(json.dumps(data.summary,indent=2),flush=True)
    import torch,transformers
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print('[ENV]',sys.executable,sys.version.split()[0],torch.__version__,transformers.__version__)
    print('[RESULTS]',root,flush=True)
    import features
    if a.mode=='check':
        for i in (0,-1):
            r=data.rows[i]
            data.image(r['reference_dir']+'/rgb.png')
            data.image(r['query_dir']+'/rgb.png')
            data.roi(r)
        model=features.load_backbone('cpu')
        print('[DINO CACHE PASS]',model.config.model_type,flush=True)
        del model
        info=gpu_info()
        write(root/'preflight.json',dict(dataset=data.summary,gpu=info,code=key))
        print('[READY] Verified. Training has not started.' if not info['busy'] else
              '[READY] Verified. GPU 1 is busy. Wait for it to become free.',flush=True)
        return
    info=gpu_info()
    require(not info['busy'] or os.getenv('ALLOW_SHARED_GPU') == '1','GPU 1 is in use. Wait and rerun. No fallback to GPU 0.')
    require(info['free_mib']>=6144,'Insufficient free VRAM')
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expected only one visible GPU')
    device=torch.device('cuda:0')
    require('A5000' in torch.cuda.get_device_name(device),'Unexpected CUDA device')
    print('[CUDA PASS] physical 1 -> logical cuda:0',flush=True)
    torch.manual_seed(42)
    if a.mode=='smoke':
        enc=features.Encoder(features.load_backbone(device),device,a.batch_size)
        out=enc.stage(data,data.groups['31161/dragon/step_020'][:2])
        require(out['reference'].shape==(2,1557),'Unexpected sample shape')
        print('[SMOKE PASS] Two pairs. No training.')
        return
    folder=root/('seed42_b'+str(a.batch_size))
    folder.mkdir(exist_ok=True)
    if (folder/'report.json').exists():
        print('Already completed:',folder/'report.json')
        return
    require(shutil.disk_usage(root).free>512*1024**2,'Free at least 512 MiB for features and checkpoints')
    import heads
    write(folder/'split.json',dict(data.summary,code=key,batch_size=a.batch_size,epochs=100,seed=42,
          train_ids=[data.four[i]['sample_id'] for i in data.tr4],
          validation_ids=[data.four[i]['sample_id'] for i in data.va4]))
    arr=features.build_cache(data,folder/'cache',device,a.batch_size)
    heads.train(data,arr,folder,device)
    print('[TRAIN PASS]',folder/'report.json')

if __name__=='__main__':
    main()
