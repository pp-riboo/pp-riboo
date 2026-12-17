"""Keep original uint8 pixels on-device. Random transforms stay in the training step."""
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from types import SimpleNamespace

from archive import require,LABELS

GIB=1<<30
FRAME=512*512*3

def threaded(fn,items,workers):
    if workers==0:
        yield from map(fn,items)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs=deque()
        for item in items:
            jobs.append(pool.submit(fn,item))
            if len(jobs)>=workers*3:yield jobs.popleft().result()
        while jobs:yield jobs.popleft().result()

def build_pixels(data,names,device,budget,workers,rank):
    # Prefer references then queries. Any overflow stays in ordinary host RAM.
    n=min(len(names),max(0,int(budget)//FRAME))
    def allocate(size,dev):return torch.empty((size,512,512,3),dtype=torch.uint8,device=dev)
    while True:
        try:
            hot=allocate(n,device)
            break
        except torch.cuda.OutOfMemoryError:
            if n==0:raise
            n=max(0,n-512)
            torch.cuda.empty_cache()
    cold=allocate(len(names)-n,'cpu')
    print(f'[CACHE {rank}] GPU {n}/{len(names)} frames = {n*FRAME/GIB:.2f} GiB, host spill {len(cold)*FRAME/GIB:.2f} GiB',flush=True)
    def read(path):return data.image(path+'/rgb.png')
    for dest,keys in ((hot,names[:n]),(cold,names[n:])):
        chunk=[]
        for j,rgb in enumerate(threaded(read,keys,workers),1):
            chunk.append(rgb)
            if len(chunk)==32 or j==len(keys):
                dest[j-len(chunk):j].copy_(torch.from_numpy(np.stack(chunk)))
                chunk.clear()
            if j%1500==0:print(f'[CACHE {rank}] decoded {j}/{len(keys)} on {dest.device}',flush=True)
    return hot,cold

from archive import FIELDS
class Cache:
    def __init__(self,d,ids,device,budget,workers,rank):
        self.device=device
        self.d=d
        names=list(dict.fromkeys(d.rows[i][k] for k in FIELDS for i in ids))
        self.lookup={k:i for i,k in enumerate(names)}
        self.hot,self.cold=build_pixels(d,names,device,budget,workers,rank)

    def get(self,ids):
        pos=[self.lookup[self.d.rows[i][k]] for i in ids for k in FIELDS]
        n=len(self.hot)
        if not n:
            frames=self.cold.index_select(0,torch.tensor(pos)).to(self.device)
        else:
            hotids=torch.tensor([i if i<n else 0 for i in pos],device=self.device)
            frames=self.hot.index_select(0,hotids)
            missing=[j for j,i in enumerate(pos) if i>=n]
            if missing:
                update=self.cold.index_select(0,torch.tensor([pos[j]-n for j in missing]))
                frames.index_copy_(0,torch.tensor(missing,device=self.device),update.to(self.device))
        return frames.view(-1,2,512,512,3)
