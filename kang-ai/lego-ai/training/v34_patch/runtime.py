import os,sys,subprocess,hashlib,json,getpass
from pathlib import Path
from archive import require,sha,RUN,ARCHIVE_SHA,MODEL,REV

ROOT=Path.home()/'lego-ai'
ZIP=ROOT/'transfer'/(RUN+'.zip')
BASE=ROOT/'results'/'v34_patch'
UUID='GPU-4ca69042-f302-5514-3c1d-9d5035f5e481'
HERE=Path(__file__).resolve().parent

def check_host():
    require(getpass.getuser()=='gpuuser' and sys.prefix==sys.base_prefix and
            not os.getenv('CONDA_PREFIX') and not os.getenv('VIRTUAL_ENV'),'Use the department system Python and team account')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==UUID,'Use bash run.sh for GPU isolation.')

def gpu(allow_shared,execute=True):
    cmd=['nvidia-smi','-i','1']
    def query(field):
        return subprocess.check_output(cmd+[field,'--format=csv,noheader,nounits'],text=True).strip()
    row=query('--query-gpu=index,uuid,pci.bus_id,name,memory.free,utilization.gpu')
    print('[GPU 1]',row,flush=True)
    i,uid,pci,name,free,load=[x.strip() for x in row.split(',')]
    require(i=='1' and uid==UUID and pci.lower().endswith(':02:00.0') and 'A5000' in name,'GPU assignment changed')
    busy=bool(query('--query-compute-apps=pid')) or float(load)>10
    if not execute:
        print('GPU 1 is busy' if busy else 'GPU 1 appears idle')
        return
    require(not busy or allow_shared,'GPU 1 is busy. Use --shared only when concurrent use is allowed.')
    require(int(free)>=6144,'Insufficient free VRAM, wait and retry.')
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expected one visible CUDA device')
    require('A5000' in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),'Expected RTX A5000 with BF16')
    if allow_shared:
        free_live,total=torch.cuda.mem_get_info(0)
        cap=min(.40,(min(free_live,int(free)*1024**2)-2048*1024**2)/total)
        require(cap>0,'Insufficient free memory')
        torch.cuda.set_per_process_memory_fraction(cap,0)
        print('[SHARED] PyTorch allocator limit %.2f GiB'%(cap*total/2**30),flush=True)
    return torch.device('cuda:0')

def signature():
    return dict(model=MODEL,revision=REV,archive=ARCHIVE_SHA,
                code={n:sha(HERE/n) for n in ['archive.py','pairs.py','batches.py','model.py','engine.py','runtime.py','main.py','run.sh']})

def own_lock():
    import fcntl
    BASE.mkdir(exist_ok=True,parents=True)
    lock=(ROOT/'results/v32_full_training.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another LEGO training job is already active.')
    return lock
