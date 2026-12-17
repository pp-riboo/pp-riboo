"""Select ordered groups of 4 same-product state candidates without reading any photo scores."""
from atlas12 import HOME12,SHELF12,registered12,sourced12,A,read09,sha09,frozen_file
from omrshape10 import canonical_poses
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
S13=HOME12.parent/'v13'
BOOK13=S13/'ordered.json'
PLAN13=read09(A/'protocol13.json')
PRIOR13=HOME12/'retake/products.json'
FILES13=[HOME12.parent/'v10/omrbank/chosen.json',HOME12.parent/'v11/scope/test-codes.json',HOME12/'scope.json',PRIOR13,SHELF12]
def family13():
    older=read09(FILES13[0])['parts']
    previous=read09(FILES13[1])['products']
    later=read09(FILES13[2])['members']
    large=read09(PRIOR13)['records']
    train=older['train']+later['train']
    dev=older['dev']
    archive=older['test']+previous+later['test']
    out={}
    shapes=defaultdict(set)
    for split,rows in [('train',train),('dev',dev),('blocked',archive)]:
        for r in rows:
            key=r['set'].split('-')[0]
            assert key not in out
            out[key]=split
            shapes[r['geometry']].add(split)
    for r in large:
        out[r['product']]='blocked'
        shapes[r['geometry']].add('blocked')
    for code in read09(A/'omrplan10.json')['holdout']:out[code]='blocked'
    return out,shapes
def identity13():
    return dict(public=[sha09(p) for p in FILES13],implementation=sha09(A/'steps13.py'),policy=sha09(A/'protocol13.json'))
@lru_cache(15000)
def shape13(key):
    r,p=sourced12(key)
    return canonical_poses(r['part'])
def options13():
    files=defaultdict(list)
    for v in registered12().values():
        if v['placements']<=32:files[(v['product'],v['block'])].append(v)
    groups=defaultdict(list)
    for (part,block),r in files.items():
        for n in range(3,len(r)):
            cells=r[n-3:n+1]
            if cells[-1]['step']-cells[0]['step']!=3:continue
            assert all(a['step']+1==b['step']and a['placements']<b['placements']for a,b in zip(cells,cells[1:]))
            groups[part.split('-')[0]].append(tuple(k['id']for k in cells))
    return groups
def prepare13():
    roles,other=family13()
    g=options13()
    rng=np.random.default_rng(PLAN13['seed'])
    used=set();results={}
    for name,n in PLAN13['n'].items():
        pool=sorted(k for k in g if roles.get(k,'test')==name)
        rng.shuffle(pool)
        rows=[]
        # Pick without scores, favoring non-trivial sizes while distributing designs.
        rejected=0
        for code in pool:
            options=list(g[code]);rng.shuffle(options)
            desired=12+(len(rows)%20)
            options.sort(key=lambda r:abs(registered12()[r[-1]]['placements']-desired))
            for keys in options:
                h=[shape13(key)for key in keys]
                if len(set(h))!=4 or used.intersection(h)or any(other[k]-{name} for k in h):
                    rejected+=1;continue
                parts=[sourced12(k)[0]['part']for k in keys]
                if not all(parts[-1][:len(r)]==r for r in parts[:-1]):raise ValueError('not cumulative')
                rows.append(dict(code=code,keys=list(keys),parts=list(map(len,parts)),hashes=h))
                used.update(h);break
            if len(rows)==n:break
        print(name,len(rows),len(pool),'products','rejected sequences',rejected,flush=True)
        if len(rows)!=n:raise ValueError('not enough products')
        results[name]=rows
    frozen_file(BOOK13,dict(config=identity13(),data=results))
@lru_cache(1)
def blocks13():
    values=read09(BOOK13)
    assert values['config']==identity13()
    roles,other=family13()
    all_codes=set();used=set()
    for name,group in values['data'].items():
        assert len(group)==PLAN13['n'][name]
        for r in group:
            assert roles.get(r['code'],'test')==name and r['code']not in all_codes
            assert not used.intersection(r['hashes'])and all(not other[k]-{name}for k in r['hashes'])
            assert [shape13(k)for k in r['keys']]==r['hashes']
            all_codes.add(r['code']);used.update(r['hashes'])
    return values['data']
if __name__=='__main__':
    prepare13()
    print(len(options13()),'searchable four-state products',sum(len(t)for t in blocks13().values()))
