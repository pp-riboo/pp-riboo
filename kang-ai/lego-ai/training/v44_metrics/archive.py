"""V3.2 full dataset reader. Keep the verified ZIP intact, including its original file paths."""
import collections, hashlib, io, json, math, os, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

RUN = 'full_v32_312_gpu_pose'
ARCHIVE_SHA = 'a179331cb612c95156d53b90a1b8130158206a100975efa5c1d6621bcf90da2a'
MODEL = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
REV = '5931719e67bbdb9737e363e781fb0c67687896bc'


LABELS = ('normal','missing','wrong_position','wrong_rotation')
def require(ok, msg):
    if not ok: raise ValueError(msg)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''): h.update(b)
    return h.hexdigest()
def atomic(path, save):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f: save(f)
    os.replace(tmp,path)
def write(p, data):
    atomic(p, lambda f:f.write(json.dumps(data,indent=2,allow_nan=False).encode()))

from pairs42 import Pairs,NEW,KEYS as FIELDS
from collections import Counter,defaultdict
import random
HERE=Path(__file__).resolve().parent
EXTRA='lego_v42_all.zip'
META=json.loads((HERE/'groups.json').read_bytes())
OLD={'31048','31066','31157','31161'}
HOLD={'31009','75892'}
VAL={'31153'}|HOLD
TRAIN=set(META['split']['train'])-HOLD
MODERN=TRAIN-OLD
require(len(OLD)==4 and len(MODERN)==10 and not VAL&TRAIN,'Invalid product split')
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def product(stage):return stage.split('/')[0]
def assembly(stage):return stage.rsplit('/',1)[0]

class Data:
    def __init__(self,folder,preview=None,original=None):
        if preview is None:
            with zipfile.ZipFile(folder/EXTRA) as z:
                summary=json.loads(z.read('summary.json'))
                require(summary['additional_plan']==META['plan'] and summary['products']==META['split'],'Wrong generation plan')
                self.manifest=hashlib.sha256(z.read('binary.json')).hexdigest()
                files={NEW:set(z.namelist())}
                files['sub4']=files[NEW]
            files[RUN]=files[NEW]
            require(self.manifest==summary['sha256_binary'],'Pair list changed')
            self.ds=Pairs.archives(folder)
            for r in self.ds.rows:
                require(all(r[k]+'/rgb.png' in files[r['dataset_root']] for k in FIELDS),'Missing RGB')
        else:
            self.ds=preview
            self.manifest='PREVIEW'
        self.rows=self.ds.rows
        self.val={k:[] for k in ['base','sub']+sorted(HOLD)}
        self.groups=META['stages']
        self.norm=self.ds.norm
        self.pool=defaultdict(list)
        self.reasons={}
        stages=defaultdict(list)
        for i,r in enumerate(self.rows):
            s=r['stage'];p=r['product_id']
            require(r['label'] in LABELS and r['dataset_root']=={'base':RUN,'sub':'sub4','modern':NEW}[self.groups[s]['source']],'Bad metadata')
            stages[s].append(i)
            if p in VAL:
                self.val[self.groups[s]['source'] if p=='31153' else p].append(i)
            else:require(p in TRAIN,'Reserved product in training')
        if preview is None:
            require(set(stages)==set(self.groups),'Unexpected stage list')
            require(len(self.val['base'])==1246 and len(self.val['sub'])==4000,'Legacy validation changed')
            for k,v in self.val.items():
                require({self.rows[i]['binary_label'] for i in v}=={'normal','error'},'Incomplete validation '+k)
        self.audit={}
        candidates=defaultdict(list)
        for s,ids in stages.items():
            g=self.groups[s]
            errors=[i for i in ids if self.rows[i]['binary_label']=='error']
            ok=[i for i in errors if self.rows[i].get('quality_status')=='usable_candidate']
            why=None
            if product(s) in VAL:why='validation'
            elif g['parent']>=.5:why='parent_overlap'
            elif g['n']<4:why='under_four_parts'
            elif not errors:why='normal_only'
            elif not ok:why='partial_only'
            self.audit[s]=dict(status=why or 'candidate',parts=g['n'],pairs=len(ids),errors=len(errors),usable=len(ok),
                               representative=None,overlap=None)
            if why:continue
            for i in ok:
                r=self.rows[i];normal=self.rows[self.norm[r['reference_dir']]]
                require(normal['stage']==s and normal['view_id']==r['view_id'] and normal['angle']==r['angle'],'Unmatched control')
            # Prefer diverse visible fault targets. Always compare directly to a kept stage.
            priority=(len({self.rows[i]['target_instance_id'] for i in ok}),len({self.rows[i]['state_id'] for i in ok}),len(ok),g['n'])
            candidates[assembly(s)].append((priority,s,ok))
        for key,entries in sorted(candidates.items()):
            kept=[]
            for _,s,ids in sorted(entries,reverse=True):
                n=self.groups[s]['n']
                # Within an assembly the checked MPD prefix is unchanged in pose and colour.
                ratio,t=max(((min(n,m)/max(n,m),t) for m,t in kept),default=(0,None))
                if ratio>=(.9 if product(s) in OLD else .96):
                    self.audit[s].update(status='near_stage',representative=t,overlap=round(ratio,5))
                else:
                    kept.append((n,s))
                    self.audit[s]['status']='kept'
                    self.pool[s]=ids
        self.by_product={p:sorted(s for s in self.pool if product(s)==p) for p in sorted(TRAIN)}
        self.train=sorted(set(i for ids in self.pool.values() for j in ids for i in (j,self.norm[self.rows[j]['reference_dir']])))
        require(not set(self.train).intersection(i for v in self.val.values() for i in v),'Split overlap')
        self.selection=dict(stages=len(self.pool),eligible_pairs=len(self.train),by_product={p:len(v) for p,v in self.by_product.items()},
          validation={k:len(v) for k,v in self.val.items()},status=dict(Counter(x['status'] for x in self.audit.values())))
    def image(self,key):return self.ds.image(key)
    def close(self):self.ds.close()

def quota(counts):
    # 40 legacy + 120 modern stages. Limit exposure for products with scarce usable stages.
    for size in range(160,31,-32):
        result=Counter()
        for bank,goal,cap in [(OLD,size//4,12),(MODERN,size*3//4,16)]:
            for _ in range(goal):
                choices=[p for p in sorted(bank) if result[p]<min(cap,counts[p])]
                if not choices:break
                p=min(choices,key=lambda p:(result[p],-counts[p],p))
                result[p]+=1
        if sum(result.values())==size and set(result)==TRAIN and max(result.values())<=size*.10:
            return dict(sorted(result.items()))
    raise ValueError('Insufficient usable stages for 75:25 sampling. Inspect selection.json.')

def schedule(d,seed=42,epochs=100):
    rng=random.Random(seed)
    q=quota(d.selection['by_product'])
    seen=Counter();orders=[]
    for epoch in range(epochs):
        pairs=[]
        for p,num in q.items():
            choices=d.by_product[p].copy()
            used=Counter()
            for j in range(num):
                def cost(s):
                    g=d.groups[s]
                    return seen[s]+.55*used[g['mpd']]+.3*used[assembly(s)]+rng.random()*.49
                s=min(choices,key=cost);choices.remove(s)
                used[d.groups[s]['mpd']]+=1;used[assembly(s)]+=1
                seen[s]+=1
                def keys(i):
                    r=d.rows[i]
                    return ((s,r['target_instance_id'],r['label']),r['state_id'],r['reference_dir'],i)
                def priority(i):
                    target,state,view,idx=keys(i)
                    return (seen[target],seen[state],seen[idx],seen[view],rng.random())
                i=min(d.pool[s],key=priority)
                seen.update(keys(i))
                pairs.append((d.norm[d.rows[i]['reference_dir']],i))
        # Both ranks receive balanced, disjoint samples with no stage shared across ranks.
        rng.shuffle(pairs)
        order=[]
        for j in range(0,len(pairs),8):
            block=pairs[j:j+8]
            shards=[]
            for half in (block[:4],block[4:]):
                ids=[i for ab in half for i in ab]
                rng.shuffle(ids)
                shards.append(ids)
            order.extend(i for pair in zip(*shards) for i in pair)
        require(len(set(order))==len(order)==2*sum(q.values()),'Sampler duplicated an image')
        orders.append(order)
    return orders

def exposure(d,plans):
    used=Counter(d.rows[i]['stage'] for plan in plans for i in plan if d.rows[i]['binary_label']=='error')
    indices=Counter(i for plan in plans for i in plan)
    q=quota(d.selection['by_product'])
    return dict(stages_per_product=q,percent={k:round(100*v/sum(q.values()),3) for k,v in q.items()},
                pairs_per_epoch=len(plans[0]),unique_pairs=len(indices),peak_pair_visits=max(indices.values()),
                unique_stages=len(used),stage_visits=dict(used),order_sha256=digest(plans))

