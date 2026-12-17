"""A search index over existing licensed OMR subassembly steps, not a source of training supervision."""
from omrshape10 import CAT,LIB,EXPECTED,read09,sha09,A,every,parse_row,split_model,part_xyz,library,frozen_file
from pixref12 import HOME12
from functools import lru_cache
from collections import Counter,defaultdict
import numpy as np,json,re
SHELF12=HOME12/'available.json'
def table12():
    from omrchoose10 import BANK
    stamp=read09(BANK)
    assert stamp['catalog']==sha09(CAT) and stamp['lib']==sha09(LIB) and stamp['raw']==EXPECTED
    return dict(source=stamp['catalog'],lib=stamp['lib'],code=sha09(A/'atlas12.py'))
@lru_cache(50000)
def hull12(file,loc,rotation):
    # Identical broad test to omrshape10.connected_boxes, with shared placements calculated once.
    row=dict(design=file,center=loc,rot=rotation,color=71)
    a,f,_=part_xyz(row)
    return a.min(0),a.max(0),len(f)
def contact12(parts):
    lo,hi,n=zip(*(hull12(p['design'],tuple(p['center']),tuple(p['rot']))for p in parts))
    if sum(n)>46000:return 'triangles'
    lo=np.stack(lo);hi=np.stack(hi)
    d=np.maximum(lo[:,None],lo[None])-np.minimum(hi[:,None],hi[None])
    conn=(d<=.00034).all(-1)&((d<-.0008).sum(-1)>=2)
    reachable={0}
    while True:
        add=set(np.flatnonzero(conn[list(reachable)].any(0)))-reachable
        if not add:break
        reachable.update(add)
    return ''if len(reachable)==len(parts)else 'separate'
def trace12(lines,stage):
    labels=[];j=1
    for ln in lines:
        z=ln.split()
        if z[:2]in (['0','STEP'],['0','ROTSTEP']):j+=1
        if j>stage:break
        if z[:1]!=['1']:continue
        n,cl,v,m=parse_row(ln)
        labels.append(dict(design=n,color=int(cl),center=v.round(5).tolist(),rot=m.flatten().round(6).tolist(),omr_step=j))
    return labels
def index12():
    base=table12()
    by_source=defaultdict(list);items=[];skips=Counter()
    for j,r in enumerate(read09(CAT)['records']):by_source[r['source']].append((j,r))
    for ix,raw in every():
        if ix not in by_source:continue
        blocks=list(split_model(raw['mpd_content']).values())
        most=defaultdict(int)
        for j,r in by_source[ix]:
            b=r['block'];most[b]=max(most[b],r['stage'])
        trace={b:trace12(blocks[b],k)for b,k in most.items()}
        for j,r in by_source[ix]:
            assert raw['set_num']==r['set']
            if not re.fullmatch('c[0-9]{4}-[0-9]{3}-[0-9]{3}',r['id']):
                skips['address']+=1;continue
            if r['id']!=f"c{ix:04}-{r['block']:03}-{r['stage']:03}":raise ValueError('address')
            labels=[v for v in trace[r['block']]if v['omr_step']<=r['stage']]
            assert [{a:b for a,b in p.items()if a!='omr_step'}for p in labels]==r['part']
            new=[p for p in labels if p['omr_step']==r['stage']]
            assert [i for i,p in enumerate(labels,1)if p['omr_step']==r['stage']]==r['add']
            try:bad=contact12(r['part'])
            except (KeyError,RecursionError,UnicodeError,TypeError,ValueError):bad='dependency'
            if bad:skips[bad]+=1;continue
            items.append(dict(id=r['id'],product=r['set'],block=r['block'],step=r['stage'],placements=len(labels),
                index=j,steps=[p['omr_step']for p in labels],add=[p['design'][:-4]for p in new]))
        if ix%200==0:print('index',ix,len(items),flush=True)
    assert len({p['id']for p in items})==len(items)
    products=Counter(p['product'].split('-')[0]for p in items)
    sizes=Counter(p['placements']for p in items)
    meta=dict(records=len(items),codes=len(products),more_than_one=sum(n>1 for n in products.values()),
          positions_over_32=sum(v for k,v in sizes.items()if k>32),skipped=dict(skips),
          possible=sum(len(q)for q in by_source.values()),distinct_added=len({a for p in items for a in p['add']}))
    assert meta['records']+sum(skips.values())==meta['possible']
    print('summary',meta,flush=True)
    frozen_file(SHELF12,dict(anchor=base,stats=meta,entries=items,
       caution='Mechanical catalogue only. Bounding-box adjacency and local library checks. Not proof of legal connections, official stage numbers, complete builds or recognition. No weight training.'))
@lru_cache(1)
def registered12():
    d=read09(SHELF12)
    assert d['anchor']==table12()
    return {r['id']:r for r in d['entries']}
@lru_cache(1)
def sourcebook12():
    assert registered12()
    return read09(CAT)['records']
def sourced12(code):
    r=registered12().get(code)
    if r is None:raise ValueError('unknown section')
    ref=sourcebook12()[r['index']]
    if ref['id']!=code or (ref['set'],ref['block'],ref['stage'])!=(r['product'],r['block'],r['step']):raise ValueError('metadata')
    if len(r['steps'])!=len(ref['part'])or len(r['steps'])!=r['placements']:raise ValueError('incomplete steps')
    if [j for j,m in enumerate(r['steps'],1)if m==r['step']]!=ref['add']:raise ValueError('step')
    return ref,[dict(p,omr_step=k)for p,k in zip(ref['part'],r['steps'])]
if __name__=='__main__':index12()
