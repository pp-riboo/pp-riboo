"""Keep original uint8 pixels on-device. Random transforms stay in the training step."""
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from types import SimpleNamespace
from batches import loader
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

class Bank:
    def __init__(self,ds,ids,lookup,hot,cold,device,workers):
        self.hot,self.cold=hot,cold
        self.device=device
        self.ids=ids
        self.row_ids=[];self.angles=[]
        idx=[];labels=[];errors=[];masks=[]
        def get(i):return ds.masks(i)
        for i,mask in zip(ids,threaded(get,ids,workers)):
            r,known=ds.items[i]
            idx.append([lookup[r[k]] for k in ('reference_dir','query_dir')])
            self.row_ids.append(r['sample_id']);self.angles.append(round(r['pair_angle_deg'],2))
            labels.append(LABELS.index(r['label']) if known else -100)
            errors.append(int(r['label']!='normal'))
            masks.append(mask)
        self.idx=torch.tensor(idx,dtype=torch.long)
        self.y=torch.tensor(labels);self.e=torch.tensor(errors)
        self.m=torch.from_numpy(np.stack(masks))
        if not len(cold):
            self.on_gpu=self.idx.to(device)
        self.yg=self.y.to(device);self.eg=self.e.to(device);self.mg=self.m.to(device)

    def batches(self,order,batch,training):
        for start in range(0,len(order),batch):
            ids=order[start:start+batch]
            cpu=torch.tensor(ids,dtype=torch.long)
            ix=cpu.to(self.device)
            if not len(self.cold):
                indices=self.on_gpu.index_select(0,ix).flatten()
                frames=self.hot.index_select(0,indices)
            else:
                refs=self.idx.index_select(0,cpu).flatten()
                missing=refs>=len(self.hot)
                if len(self.hot):
                    frames=self.hot.index_select(0,refs.clamp_max(len(self.hot)-1).to(self.device))
                    where=missing.nonzero().flatten()
                    if len(where):
                        update=self.cold.index_select(0,refs[where]-len(self.hot))
                        frames.index_copy_(0,where.to(self.device),update.to(self.device))
                else:frames=self.cold.index_select(0,refs).to(self.device)
            y,e,m=(self.yg[ix],self.eg[ix],self.mg[ix]) if training else (self.y[cpu],self.e[cpu],self.m[cpu])
            yield dict(id=[self.row_ids[i] for i in ids],rgb=frames.view(-1,2,512,512,3),
                       y=y,error=e,mask=m,angle=torch.tensor([self.angles[i] for i in ids],dtype=torch.float64))

def make_readers(train,val,rank,device,budget,workers,stream):
    require(len(val)%2==0,'Even validation count required')
    v=len(val)//2
    vids=list(range(rank*v,(rank+1)*v))
    if stream:
        def batches(order,size,training):
            ds=train if training else val
            indices=order if training else [vids[i] for i in order]
            return loader(ds,SimpleNamespace(batch_size=size,workers=workers),indices)
        return batches,0
    groups=[(train,list(range(len(train)))),(val,vids)]
    names=list(dict.fromkeys(ds.items[i][0][k] for k in ('reference_dir','query_dir') for ds,ids in groups for i in ids))
    lookup={k:i for i,k in enumerate(names)}
    hot,cold=build_pixels(train.data,names,device,budget,workers,rank)
    t,vv=[Bank(ds,ids,lookup,hot,cold,device,workers) for ds,ids in groups]
    train.data.z.close()
    def batches(order,size,training):return (t if training else vv).batches(order,size,training)
    return batches,len(hot)
