"""Only pre-approved image pairs and weak change masks are exposed to the trainer."""
from pathlib import Path
import io, json, hashlib, zipfile, collections, math
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
VERSION='V5-01'
KINDS=('missing','shift','rotate')
FILES=('data5.py','model5.py','train5.py','run.sh','split.json')
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def code_hash():
    return sha(b''.join((HERE/p).read_bytes() for p in FILES))
def split():
    spec=json.loads((HERE/'split.json').read_bytes())
    prods=spec['products']
    require(collections.Counter(t['fold'] for t in prods.values())=={'train':136,'val':24},'unexpected split')
    groups=[{t['group'] for t in prods.values() if t['fold']==fold} for fold in ('train','val')]
    require(not groups[0]&groups[1],'related products cross split')
    require(len({sig for x in prods.values() for sig in x['stages'].values()})==800,'duplicate steps')
    return spec
def validate(rows):
    spec=split()['products']
    by_match=collections.defaultdict(dict)
    hashes=set()
    for row in rows:
        pid=row['product']
        p=spec[pid]
        stage=row['stage']
        require(row['split']=='train_candidate' and row['group']==p['group'] and p['stages'][stage]==row['signature'],'Product provenance mismatch')
        m=row['match']
        kind=m.split('/')[-1]
        require(kind in KINDS and m==stage+'/'+kind,'Wrong match')
        y=row['label']
        require(y in (0,1) and y not in by_match[m],'Invalid or repeated label')
        role=('normal','error')[y]
        require(row['kind']==(kind if y else 'normal'),'Wrong kind')
        require(row['query']==m+'/'+role+'.png' and row['reference']==m+'/'+role+'_ref.png','Wrong pair paths')
        require(row['query_sha'] not in hashes,'Duplicate query')
        hashes.add(row['query_sha'])
        by_match[m][y]=row
    out=[]
    for m,rs in sorted(by_match.items()):
        require(set(rs)=={0,1},'Unpaired data')
        pid=rs[0]['product']
        require(rs[1]['product']==pid,'Cross-product pair')
        out.append(dict(id=m,pid=pid,group=spec[pid]['group'],fold=spec[pid]['fold'],kind=rs[1]['kind'],rows=[rs[0],rs[1]]))
    require({x['fold'] for x in out}=={'train','val'},'Missing fold')
    return out

class Bank:
    def __init__(self,path,allow_preview=False):
        self.path=path
        with zipfile.ZipFile(path) as z:
            names=z.namelist()
            require(len(set(names))==len(names),'Duplicate ZIP member')
            raw=z.read('index.json')
            obj=json.loads(raw)
            require(obj['version']==VERSION and obj['source']==split()['source'],'Unexpected dataset')
            require(obj['code']==code_hash(),'Use the exact code bundled with this data')
            require((obj['complete'] and obj['done']==800) or allow_preview,'Partial run')
            self.items=validate(obj['pairs'])
            self.mask=obj['masks']
            self.sha=sha(raw)
            require(set(self.mask)=={x['id'] for x in self.items},'Mask list mismatch')
        self.train=[i for i,m in enumerate(self.items) if m['fold']=='train']
        self.val=[i for i,m in enumerate(self.items) if m['fold']=='val']
        self.yinfo=[self.items[i] for i in self.val]
        pc=collections.Counter(self.items[i]['pid'] for i in self.train)
        gc=collections.Counter(g for _,g in {(self.items[i]['pid'],self.items[i]['group']) for i in self.train})
        # Downweight large product families and dense products without repeating tiny products.
        w=np.array([1/(max(pc[m['pid']],4)**.65*max(gc[m['group']],1)**.35) for m in self.items])
        self.weights=(w/w[self.train].mean()).astype('f')
        self.summary={}
        for fold,ids in [('train',self.train),('val',self.val)]:
            self.summary[fold]=dict(products=sorted({self.items[i]['pid'] for i in ids}),
                stages=len({self.items[i]['rows'][0]['stage'] for i in ids}),
                normal=len(ids),errors=dict(collections.Counter(self.items[i]['kind'] for i in ids)))
    def decode(self,z,i):
        m=self.items[i]
        def image(path,digest,mode,sz):
            b=z.read(path)
            require(sha(b)==digest,'Hash mismatch '+path)
            with Image.open(io.BytesIO(b)) as im:
                require(im.size==(sz,sz) and im.mode==mode,'Unexpected image format')
                return np.asarray(im)
        x=np.stack([image(r[k],r[k+'_sha'],'RGB',512) for r in m['rows'] for k in ['reference','query']])
        mask=image(m['id']+'/visible_delta.png',self.mask[m['id']],'L',256)
        require(mask.max()==255,'Empty change mask')
        # Visible ownership changes, not an exact ground-truth silhouette.
        patch=mask.reshape(32,8,32,8).mean((1,3)).astype('f')/255
        return x.reshape(2,2,512,512,3),patch
    def batch(self,ids,device):
        import torch
        x=self.x[ids].to(device,non_blocking=True)
        return x,self.masks[ids].to(device,non_blocking=True)
    def cache(self,device):
        import torch
        n=len(self.items)
        self.x=torch.empty(n,2,2,512,512,3,dtype=torch.uint8,device=device)
        self.masks=torch.empty(n,32,32,device=device)
        with zipfile.ZipFile(self.path) as z:
            for i in range(n):
                x,y=self.decode(z,i)
                self.x[i].copy_(torch.from_numpy(x))
                self.masks[i].copy_(torch.from_numpy(y))
    def batches(self,epoch,bs,rank,world):
        rng=np.random.default_rng(42+epoch)
        ids=rng.permutation(self.train)
        step=world*bs
        for j in range(0,len(ids),step):
            real=ids[j:j+step]
            n=len(real)
            # Mask padding, so every match contributes exactly once even for an odd last batch.
            local=np.arange(rank,n+(-n)%world,world)
            pos=real[local%n]
            yield pos.tolist(), self.weights[pos]*(local<n)*world/n

