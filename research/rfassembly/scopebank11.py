"""Reserve additional subassemblies. Do not use v10 test products again in the new benchmark."""
from omrchoose10 import *
PLAN_FULL=read09(A/'scopeplan11.json')
FULL=A/'private'/'v11'/'scope'
def prior_codes():
    return {r['set'].split('-')[0]for split in segments().values()for r in split}|set(OPT['holdout'])
def older():
    return {r['geometry']for split in segments().values()for r in split}
def full_choose():
    assert sha09(CAT)==read09(BANK)['catalog']
    used=prior_codes()
    seen=older()
    rng=np.random.default_rng(PLAN_FULL['seed'])
    records=[]
    groups=defaultdict(list)
    for r in read09(CAT)['records']:
        code=r['set'].split('-')[0]
        if code in used or not 6<=len(r['part'])<=32 or r['add'][0]<=1:continue
        groups[code].append(r)
    keys=list(groups);rng.shuffle(keys)
    for code in keys:
        examples=groups[code];rng.shuffle(examples)
        examples.sort(key=lambda r:abs(len(r['part'])-(10+len(records)%23))+.6*abs(len(r['add'])-(len(records)%4+1)))
        for ex in examples[:18]:
            duplicate=canonical_poses(ex['part'])
            if duplicate in seen:continue
            try:
                if not connected_boxes(ex['part']):continue
            except (KeyError,ValueError,RecursionError,UnicodeError):continue
            seen.add(duplicate)
            records.append(dict(**ex,geometry=duplicate))
            break
        if len(records)==PLAN_FULL['new_test']:break
    assert len(records)==PLAN_FULL['new_test']
    frozen_file(FULL/'test-codes.json',dict(plan=sha09(A/'scopeplan11.json'),previous=sha09(BANK),code=sha09(A/'scopebank11.py'),
        products=records))
@lru_cache(1)
def scope_catalog():
    d=read09(FULL/'test-codes.json')
    assert d['plan']==sha09(A/'scopeplan11.json') and d['previous']==sha09(BANK)and d['code']==sha09(A/'scopebank11.py')
    test=d['products']
    assert len({r['set'].split('-')[0]for r in test}-prior_codes())==PLAN_FULL['new_test']
    assert len({r['geometry']for r in test}-older())==PLAN_FULL['new_test']
    return dict(train=segments()['train'],dev=segments()['dev'],test=test)
if __name__=='__main__':
    full_choose()
    print('new geometry',[(k,len(v),len({p['design']for r in v for p in r['part']}))for k,v in scope_catalog().items()])
