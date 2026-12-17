"""Frozen DINOv3 and V3.2 compatible features, computed one stage at a time."""
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from dataset import MODEL,REV,require,atomic

def load_backbone(device):
    from transformers import AutoModel
    m=AutoModel.from_pretrained(MODEL,revision=REV,local_files_only=True,trust_remote_code=False)
    require(m.config.hidden_size==768 and m.config.patch_size==16,'Wrong DINOv3 configuration')
    return m.eval().requires_grad_(False).to(device)

def summary(m):
    return np.concatenate([m.mean(0),m.std(0),np.quantile(m,[.5,.9,.95,.99],axis=0).ravel(),
                           np.sort(m,axis=0)[-min(32,len(m)):].mean(0)])

def auc(scores,mask):
    pos=scores[mask]; neg=np.sort(scores[~mask])
    if not len(pos) or not len(neg):return np.nan
    return float((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).mean()/(2*len(neg)))

class Encoder:
    def __init__(self,model,device,batch):
        self.device=device
        self.model=model
        self.batch=batch
        self.mu=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.sd=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        grid=torch.arange(1024,device=device)
        xy=torch.stack([grid//32,grid%32],-1)
        self.near=(xy[:,None]-xy[None,:]).abs().amax(-1)<=2

    @torch.inference_mode()
    def encode(self,data,paths):
        cache={}
        for offset in range(0,len(paths),self.batch):
            names=paths[offset:offset+self.batch]
            x=np.stack([data.image(n+'/rgb.png') for n in names])
            x=torch.from_numpy(x).permute(0,3,1,2).to(self.device).float()/255
            with torch.autocast('cuda',dtype=torch.float16):
                h=self.model(pixel_values=(x-self.mu)/self.sd).last_hidden_state
            require(tuple(h.shape[1:])==(1025+int(self.model.config.num_register_tokens),768),'DINO token layout')
            require(bool(torch.isfinite(h).all()),'Nonfinite DINO tokens')
            cls=F.normalize(h[:,0].float(),dim=-1)
            patch=F.normalize(h[:,-1024:].float(),dim=-1).half()
            cache.update(zip(names,zip(cls,patch)))
        return cache

    @torch.inference_mode()
    def stage(self,data,indices):
        rows=[data.rows[i] for i in indices]
        paths=sorted({r[k] for r in rows for k in ('reference_dir','query_dir')})
        cache=self.encode(data,paths)
        rois={};features=[]
        for r in rows:
            k=r['reference_dir']
            qc,q=cache[r['query_dir']]; rc,p=cache[k]
            q=F.normalize(q.float(),dim=-1);p=F.normalize(p.float(),dim=-1)
            sim=(q@p.T).clamp(-1,1)
            local=sim.masked_fill(~self.near,-float('inf'))
            maps=torch.stack([1-sim.diag(),1-local.amax(1),1-local.amax(0)],-1).cpu().numpy()
            base=torch.cat((qc,q.mean(0))).cpu().numpy()
            ref=torch.cat(((qc-rc).abs(),(q-p).abs().mean(0))).cpu().numpy()
            if k not in rois:rois[k]=data.roi(r)
            roi,empty=rois[k]
            rm=maps[roi]
            # Ground truth is used only for patch AUC, never fed into any head.
            patch_auc=[np.nan,np.nan]
            if r['label']!='normal':
                mask=data.image(r['correction_mask_path'],True)>0
                mask=mask.reshape(32,16,32,16).any((1,3)).ravel()
                patch_auc=[auc(maps[:,i],mask) for i in (0,1)]
            features.append((base,np.r_[ref,summary(maps)],summary(rm),
                             np.quantile(rm[:,:2],.95,axis=0),patch_auc,[int(empty)]))
        return {k:np.array(v,dtype=np.float32) for k,v in zip(
            ('query','reference','roi','scores','patch_auc','fallback'),zip(*features))}

def build_cache(data,path,device,batch):
    path.mkdir(parents=True,exist_ok=True)
    shapes=dict(query=1536,reference=1557,roi=21,scores=2,patch_auc=2,fallback=1)
    dest={k:np.empty((len(data.rows),n),np.float32) for k,n in shapes.items()}
    encoder=None
    for j,(name,ix) in enumerate(data.groups.items(),1):
        p=path/(name.replace('/','_')+'.npz')
        if not p.exists():
            if encoder is None:encoder=Encoder(load_backbone(device),device,batch)
            d=encoder.stage(data,ix)
            atomic(p,lambda f:np.savez(f,indices=ix,**d))
        with np.load(p,allow_pickle=False) as d:
            require(np.array_equal(d['indices'],ix),'Cache ordering mismatch '+name)
            for k,n in shapes.items():
                a=d[k]
                require(a.shape==(len(ix),n) and (k=='patch_auc' or np.isfinite(a).all()),'Bad feature block '+name)
                dest[k][ix]=a
        if j==1 or j%10==0 or j==len(data.groups):print(f'[FEATURES] {j}/{len(data.groups)} {name}',flush=True)
    del encoder
    torch.cuda.empty_cache()
    return dest
