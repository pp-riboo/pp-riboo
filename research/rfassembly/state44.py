"""Change the requested physical state, never the photographed pixels. No evaluation targets in training."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from time import perf_counter
from types import SimpleNamespace as NS
import hashlib,sys
import cv2,numpy as np
from source10 import P,A,T,read09,sha09,frozen_file,role,scan
from atlas24 import full24,MAP24,codes24,poses24
from camera10 import accepted
from maps33 import photo_list33
from observe28 import many28
from fit28 import latest28,RESULT28
from surface38 import init38
from predict30 import save30,load30

ROOT44=P/'v44'
POLICY44=ROOT44/'plan.json'
FEATURES44=ROOT44/'features'
BASE44=dict(
    target='MobileBrick. Same real captured frame of A requested once as A (normal), once as A+B (B not yet installed). A+B alongside its own physical photos supplies same-reference negatives. Joined module omissions are proxies, not a set of separate single-part faults.',
    inputs='No hiding objects, compositing, replacing the background or changing the pixels for different targets. Reference scan has independent sparse component labels from 24. Restrict the learnable support to reliably mapped visible surfaces. No RGB or mask from a second view is a classifier input.',
    role='Train and select only on the training and development components in 24, respectively. Reuse all qualifying transitions from camera10. Never include user captures, held-out families, PIXIE, 31146, test labels or 42 in a training or selection file.',
    position='Known camera from data for a diagnostic upper bound, and a second estimate with independent reproducible noise shared between normal and incomplete trials of the same exposure. Neither estimates the true performance of blind single-image pose matching.',
    extractor='Fixed detector and internal DINOv2 from 26, surface from 28. Learn the local comparator separately from the matched recognition study 43. No task-specific tuning on the 31146 or MobileBrick audit sets.',
    automatic=False)

def dataset44(split):
    assert split in ('train','dev')
    return full24(split)
def chains44(split):
    data=dataset44(split)
    rows=[]
    for reg in accepted(split):
        a,b=reg['start'],reg['goal']
        if a not in data or b not in data:continue
        base=set(a.split('_'));target=set(b.split('_'))
        assert base<target and len(target-base)==1 and role(a)==role(b)==split
        new,=target-base
        if new not in data[b]['matched']:continue
        if not any(x['origin']==new and x['usable']=='geometry'for x in data[b]['rows']):continue
        rows.append(reg)
    assert len(rows)==len({(x['start'],x['goal'])for x in rows})
    return sorted(rows,key=lambda x:(x['goal'],x['start']))
def plan44():
    frames={};module_sets={};steps={};groups={};summaries={}
    for s in ('train','dev'):
        data=dataset44(s)
        names=set(x for n in data for x in n.split('_'))
        blocks=chains44(s)
        frames[s]=[v['frame']for row in data.values()for v in row['views']]
        assert len(frames[s])==len(set(frames[s]))
        module_sets[s]=names
        steps[s]=[[b['start'],b['goal']]for b in blocks]
        groups[s]=dict(atlas=sha09(MAP24/(s+'.json')),transforms=sha09(T/(s+'-matches.json')))
        summaries[s]=dict(scenes=len(data),modules=len(names),images=len(frames[s]),links=len(blocks),goals=len({b['goal']for b in blocks}),
                          expected_comparisons=sum(len(data[b['start']]['views'])for b in blocks))
    assert set(frames['train']).isdisjoint(frames['dev'])and module_sets['train'].isdisjoint(module_sets['dev'])
    return dict(settings=BASE44,source=groups,steps=steps,summary=summaries,features=sha09(RESULT28),
                code=codes24('state44 maps33 observe28 fit28 camera10 source10 atlas24 views24 surface24 predict30'))
def framefile44(split,n):
    assert split in ('train','dev')and n in dataset44(split)
    return FEATURES44/split/(n+'.npz')
def tensor44(split,n,net):
    group=photo_list33(split,n)
    data=many28(net,group,batch=4)
    assert data['combined'].shape==(len(group),8,192,192)
    assert np.isfinite(data['combined']).all()
    return dict(rgb=group,estimate=data['combined'])
def compute44(split,net,partial=False):
    assert read09(POLICY44)==plan44()
    files={};tic=perf_counter()
    for i,n in enumerate(dataset44(split)):
        path=framefile44(split,n);meta=path.with_suffix('.json')
        if not meta.exists():
            a=tensor44(split,n,net)
            frozen_file(meta,dict(rule=sha09(POLICY44),hash=save30(path,a,ROOT44),
                             frames=len(a['rgb']),pixels=hashlib.sha256(a['rgb'].tobytes()).hexdigest()))
        d=read09(meta);assert d['rule']==sha09(POLICY44)and d['hash']==sha09(path)
        files[n]=sha09(meta)
        if not i or (i+1)%7==0:print(split,i+1,'photos only',round(perf_counter()-tic,1),'s',flush=True)
        if partial:return
    frozen_file(FEATURES44/(split+'.json'),dict(plan=sha09(POLICY44),files=files))
    print('finished',split,len(files),flush=True)
@lru_cache(3)
def read44(split,n):
    path=framefile44(split,n);check=path.with_suffix('.json')
    result=read09(FEATURES44/(split+'.json'))
    assert result['plan']==sha09(POLICY44)and sha09(check)==result['files'][n]
    meta=read09(check)
    data=load30(path,meta['hash']);assert hashlib.sha256(data['rgb'].tobytes()).hexdigest()==meta['pixels']
    return data
if __name__=='__main__':
    net=None
    for cmd in sys.argv[1:]:
        if cmd=='plan':
            rule=plan44();print(rule['summary'],flush=True);frozen_file(POLICY44,rule)
        elif cmd=='smoke':
            init38();net=latest28()
            q=tensor44('dev',next(iter(dataset44('dev'))),net)
            print('dry',q['rgb'].shape,q['estimate'].shape,q['estimate'].dtype,flush=True)
        elif cmd in ('dev','train'):
            if net is None:init38();net=latest28()
            compute44(cmd,net)
        else:raise ValueError('unknown role')
