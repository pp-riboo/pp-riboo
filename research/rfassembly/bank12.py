"""One new registered subassembly per product. Never use the validation/test scores for selecting products."""
from scopebank11 import *
from pixref12 import HOME12
PLAN12=read09(A/'protocol12.json')
BK12=HOME12/'scope.json'
def prior12():
    p=scope_catalog()['test']
    return (prior_codes()|{q['set'].split('-')[0]for q in p},older()|{q['geometry']for q in p})
def choose12():
    assert sha09(CAT)==read09(BANK)['catalog']
    rng=np.random.default_rng(PLAN12['seed'])
    queue=[k for k,n in PLAN12['additional'].items()for j in range(n)]
    rng.shuffle(queue)
    used,seen=prior12()
    work=defaultdict(list)
    for row in read09(CAT)['records']:
        code=row['set'].split('-')[0]
        if code not in used and 6<=len(row['part'])<=32 and row['add'][0]>1:work[code].append(row)
    products=list(work);rng.shuffle(products)
    selected={k:[]for k in PLAN12['additional']}
    reasons=Counter()
    for code in products:
        candidates=work[code]
        rng.shuffle(candidates)
        size=len(selected[queue[-1]])
        candidates.sort(key=lambda r:abs(len(r['part'])-(10+size%23))+.6*abs(len(r['add'])-(size%4+1)))
        for row in candidates[:20]:
            fingerprint=canonical_poses(row['part'])
            if fingerprint in seen:
                reasons['shape']+=1;continue
            try:ok=connected_boxes(row['part'])
            except (RecursionError,UnicodeError,ValueError,KeyError):
                reasons['dependency']+=1;continue
            if not ok:reasons['unconnected_or_complex']+=1;continue
            seen.add(fingerprint);used.add(code)
            key=queue.pop()
            selected[key].append(dict(**row,geometry=fingerprint));break
        if not queue:break
    print('new products',[(k,len(v))for k,v in selected.items()],len(queue),'not filled',flush=True)
    if queue:raise ValueError('insufficient eligible products')
    frozen_file(BK12,dict(members=selected,plan=sha09(A/'protocol12.json'),code=sha09(A/'bank12.py'),
        base=sha09(FULL/'test-codes.json'),catalog=sha09(CAT),reject_counts=dict(reasons)))
@lru_cache(1)
def groups12():
    d=read09(BK12)
    assert d['plan']==sha09(A/'protocol12.json')and d['code']==sha09(A/'bank12.py')
    assert d['base']==sha09(FULL/'test-codes.json')
    codes,geo=prior12()
    add=d['members']
    for k,n in PLAN12['additional'].items():
        p={q['set'].split('-')[0]for q in add[k]}
        g={q['geometry']for q in add[k]}
        assert len(p)==len(g)==n==len(add[k])and not (p&codes or g&geo)
        codes.update(p);geo.update(g)
    data=scope_catalog()
    return dict(train=data['train']+add['train'],dev=data['dev'],test=add['test'])
if __name__=='__main__':
    choose12()
    print('total',[(k,len(v),len({p['design']for r in v for p in r['part']}))for k,v in groups12().items()])
