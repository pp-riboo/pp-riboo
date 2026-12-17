"""Index additional larger, nested OMR subassemblies in the already verified research copy.
Honor declared MPD placement and inherited colors. Read model data only, never external file paths.
"""
from omrscan10 import every,EXPECTED,library,parse_row,split_model,transform_ok,signature,key_part
from reserve25 import existing25,reserve25,canonical_poses,BK12,EXTRA25
from cohort27 import HISTORY27,product27
from source10 import P,A,frozen_file,sha09,read09
from atlas24 import codes24
from collections import Counter,defaultdict
from time import perf_counter
import re,numpy as np,sys
S39=P/'v39'
TABLE39=S39/'catalog.json'
PLAN39=S39/'plan.json'
POLICY39=dict(minimum=12,maximum=146,preferred=[21,46,74,97,122],max_steps=6,seed=3923901,
    roles='Only exclude or expand by OMR product identity. Exclude prior dev, audit, next, v18 and user demo families from new assembly generation. Reserve unseen products before reading any forecast. Expanded OMR steps are not official Lego instructions.',
    reading='Include explicit LDraw redistributable license signal, standard placed parts and self-contained nested MPD references. Cap recursive depth and stop at unknown features. Accept only finite rigid part transforms. No stickers, textures, embedded binary or executable content. No identifying MPD headers in derived records.')
def policy39():
    return dict(program=codes24('catalog39 omrscan10 reserve25 omrshape10'),scope=POLICY39,source=EXPECTED,known=sha09(EXTRA25),prior=sha09(BK12),v18=sha09(HISTORY27))
def held39():
    _,used,poses=existing25()
    members=reserve25()
    prior=read09(HISTORY27)['rows']
    learn=set(product27(r)for r in members['train'])
    reused={product27(r)for r in prior}
    used=used|reused|{'31146','10696','31040','21340','76897'}
    poses=poses|{r['geometry']for r in prior}
    for role,items in members.items():
        used.update(product27(r)for r in items)
        poses.update(r['geometry']for r in items)
    return used,poses,learn-reused-{'31146','10696','31040','21340','76897'}
def decode39(row,stats):
    s=row['mpd_content']
    if not ('0 !LICENSE Redistributable under CCAL version 2.0'in s or '0 !LICENSE Licensed under CC BY 4.0'in s):
        stats['unconfirmed_license']+=1;return []
    _,names,palette=library()
    blocks=split_model(s)
    if not blocks or len(blocks)>2500:return []
    linecache={}
    def inspect(key):
        if key not in linecache:
            group=[];linecache[key]=group
            for line in blocks[key]:
                line=line.strip()
                if not line:continue
                p=line.split()
                if p[:2]in (['0','STEP'],['0','ROTSTEP']):
                    group.append('cut');continue
                if p[0]=='0':
                    if len(p)>1 and p[1]in ('!DATA','!TEXMAP','!LDCAD','!LPUB','BUFEXCHG','!COLOUR'):
                        group.append('stop');break
                    continue
                if p[0]!='1':group.append('stop');break
                try:
                    name,c,x,r=parse_row(line)
                    if not transform_ok(r)or c=='24'or c not in palette and c!='16':raise ValueError
                    if name in blocks:
                        if not name.endswith('.ldr'):raise ValueError
                    elif not re.fullmatch(r'[0-9]{2,6}[abcde]?(?:p[0-9a-z]+)?[.]dat',name)or 'ldraw/parts/'+name not in names:
                        raise ValueError
                    group.append((name,c,x,r))
                except (ValueError,TypeError,KeyError,OverflowError):group.append('stop');break
        return linecache[key]
    cache={};limit=POLICY39['maximum']
    def unfold(key,ancestry=()):
        if key in ancestry or len(ancestry)>8:raise ValueError('cycle')
        if key in cache:
            if cache[key]is None:raise ValueError('unsupported child')
            return cache[key]
        cache[key]=None
        arr=[]
        for e in inspect(key):
            if e=='cut':continue
            if e=='stop':raise ValueError('child missing dependency')
            for piece in expand(e,ancestry+(key,)):
                arr.append(piece)
                if len(arr)>limit:raise ValueError('budget')
        if not arr:raise ValueError('empty child')
        cache[key]=arr
        return arr
    def expand(e,ancestry):
        name,c,x,r=e
        if name not in blocks:
            yield e;return
        for d,k,t,m in unfold(name,ancestry):
            yield d,c if k=='16'else k,x+r@t,r@m
    result=[]
    for no,key in enumerate(blocks):
        if not key.endswith('.ldr'):continue
        members=[];keys=set();recent=0;stage=1;nested=False
        for thing in [*inspect(key),'cut']:
            if thing=='stop':break
            if thing=='cut':
                n=len(members)
                if POLICY39['minimum']<=n<=limit and recent and (nested or n>32 or n==recent or recent>4):
                    result.append(dict(set=row['set_num'],block=no,stage=stage,part=members.copy(),add=list(range(n-recent+1,n+1)),nested=nested))
                stage+=1;recent=0
                if n>=limit:break
                continue
            try:
                nested|=thing[0]in blocks
                for d,c,t,r in expand(thing,(key,)):
                    if c=='16'or len(members)>=limit or not np.isfinite(t).all()or abs(t).max()>80000 or not transform_ok(r):raise ValueError
                    item=dict(design=d,color=int(c),center=t.round(4).tolist(),rot=r.reshape(-1).round(6).tolist())
                    key_id=(d,tuple(item['center']),tuple(item['rot']))
                    if key_id in keys:raise ValueError('repeated physical part')
                    keys.add(key_id);members.append(item);recent+=1
            except (ValueError,KeyError,TypeError,OverflowError,RecursionError):break
    return result
def inventory39():
    frozen_file(PLAN39,policy39())
    if TABLE39.is_file():
        index=read09(TABLE39);assert index['policy']==sha09(PLAN39)
        print(index['counts']);return
    known,forms,train=held39();stats=Counter();records={};tic=perf_counter()
    for ix,raw in every():
        code=raw['set_num']
        if not re.fullmatch('[0-9]{3,7}-[0-9]{1,3}',code):continue
        n=code.split('-')[0];eligible=n not in known
        if not eligible and n not in train:continue
        source='unused' if eligible else 'train'
        stats[source+'_sources']+=1
        try:items=decode39(raw,stats)
        except (ValueError,KeyError,UnicodeError,IndexError):stats['unsupported']+=1;continue
        if not items:continue
        pool=records.setdefault(n,[])
        stats['fragments']+=len(items)
        # Store a bounded sample of stages per product. All score-independent.
        candidates=[]
        for k in POLICY39['preferred']:
            order=sorted(items,key=lambda x:(abs(len(x['part'])-k),-int(x['nested']),-int(x['stage']>1)))
            if not order:continue
            candidates.append(order[0])
            if len(order)>1:candidates.append(order[1])
        keep={q['geometry']for q in pool}
        for m in candidates:
            stamp=canonical_poses(m['part'])
            if stamp in keep or stamp in forms:continue
            keep.add(stamp)
            pool.append(dict(**m,source=ix,role=source,geometry=stamp))
            if len(pool)>=POLICY39['max_steps']:break
        if ix%150==0:print('expanded',ix,len(records),int(perf_counter()-tic),'s',flush=True)
    rows=[v for k,items in records.items()for v in items]
    for source in ['unused','train']:
        items=[r for r in rows if r['role']==source]
        stats[source+'_families']=len({product27(v)for v in items})
        stats[source+'_large']=len({product27(v)for v in items if len(v['part'])>50})
        stats[source+'_nested']=len({product27(v)for v in items if v['nested']})
    stats['forms']=len(rows)
    frozen_file(TABLE39,dict(policy=sha09(PLAN39),counts=dict(stats),records=rows))
    print(dict(stats),'elapsed',int(perf_counter()-tic),'s',flush=True)
if __name__=='__main__':inventory39()
