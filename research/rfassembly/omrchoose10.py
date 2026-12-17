"""Choose each product once, before any camera simulation or prediction."""
from omrshape10 import *
OPT=read09(A/'omrplan10.json')
BANK=O/'chosen.json'
def choose():
    book=read09(CAT)
    assert book['source']==EXPECTED and book['code']==sha09(A/'omrscan10.py')
    table=defaultdict(list)
    for t in book['records']:
        code=t['set'].split('-')[0]
        if code not in OPT['holdout']and 6<=len(t['part'])<=32:table[code].append(t)
    rng=np.random.default_rng(OPT['seed']);used=set();seen=set();ex=Counter()
    order=list(table);rng.shuffle(order)
    # Interleave the splits to avoid systematically favoring simpler structures for the first set.
    queue=[k for k,v in OPT['size'].items()for _ in range(v)]
    rng.shuffle(queue)
    records={k:[]for k in OPT['size']}
    for code in order:
        bucket=table[code];rng.shuffle(bucket)
        bucket.sort(key=lambda r:abs(len(r['part'])-min(32,11+len(records[queue[-1]])%22))+.3*abs(len(r['add'])-(len(records[queue[-1]])%4+1)))
        for item in bucket[:15]:
            rows=item['part'];h=canonical_poses(rows)
            if h in seen:ex['same geometry']+=1;continue
            try:valid=connected_boxes(rows)
            except (KeyError,ValueError,UnicodeError,RecursionError):ex['dependency']+=1;continue
            if not valid:ex['disconnected or complex']+=1;continue
            seen.add(h);used.add(code)
            key=queue.pop()
            records[key].append(dict(**item,geometry=h))
            break
        if len(used)and len(used)%40==0:print('products',len(used),flush=True)
        if not queue:break
    assert not queue
    assert len(used)==len(seen)==sum(OPT['size'].values())
    source={k:sha09(A/k)for k in ['omrscan10.py','omrshape10.py','omrchoose10.py','omrplan10.json','omrget10.py']}
    frozen_file(BANK,dict(source=source,raw=EXPECTED,lib=sha09(LIB),catalog=sha09(CAT),parts=records,excluded=dict(ex)))
    print({k:len(v)for k,v in records.items()},'unique designs',len(set(p['design']for k,v in records.items()for r in v for p in r['part'])),dict(ex),flush=True)
@lru_cache(1)
def segments():
    d=read09(BANK)
    for k,h in d['source'].items():assert sha09(A/k)==h
    assert d['raw']==EXPECTED and d['lib']==sha09(LIB)
    assert len(set(r['geometry']for v in d['parts'].values()for r in v))==sum(OPT['size'].values())
    assert len(set(r['set'].split('-')[0]for v in d['parts'].values()for r in v))==sum(OPT['size'].values())
    return d['parts']
if __name__=='__main__':choose()
