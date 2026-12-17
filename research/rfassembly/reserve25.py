"""Reserve more unique product IDs before viewing scores. Keep one further unopened pool for subsequent research."""
from bank12 import groups12,prior12,CAT,BK12
from atlas24 import *
from omrshape10 import canonical_poses,connected_boxes
from look23 import cook23
S25=P/'v25'
EXTRA25=S25/'products.json'
SEED25=925073
def existing25():
    g=groups12()
    prod,gids=prior12()
    prod.update(row['set'].split('-')[0]for vals in g.values()for row in vals)
    gids.update(q['geometry']for rows in g.values()for q in rows)
    assert {'31146','21340','31040'}<=prod
    return g,prod,gids
def build25():
    assert sha09(CAT)==read09(BK12)['catalog']
    paths,seen,shapes=existing25()
    work=defaultdict(list)
    for r in read09(CAT)['records']:
        code=r['set'].split('-')[0]
        if code in seen or not 6<=len(r['part'])<=32 or r['add'][0]<=1:continue
        work[code].append(r)
    names=sorted(work);rng=np.random.default_rng(SEED25)
    rng.shuffle(names);chosen=[];fail=Counter();prep=perf_counter()
    for no,code in enumerate(names,1):
        values=work[code]
        rng.shuffle(values)
        values.sort(key=lambda v:abs(len(v['part'])-(11+no%21))+.6*abs(len(v['add'])-(no%4+1)))
        for row in values[:20]:
            stamp=canonical_poses(row['part'])
            if stamp in shapes:fail['geometry']+=1;continue
            try:
                if not connected_boxes(row['part']):fail['structure_or_budget']+=1;continue
                mesh=cook23(row['part'])
                assert len(mesh.tri)<500000
            except (KeyError,ValueError,RecursionError,UnicodeError):fail['components']+=1;continue
            chosen.append(dict(**row,geometry=stamp))
            seen.add(code);shapes.add(stamp);break
        if no%40==0:print(no,'eligible',len(chosen),'seconds',round(perf_counter()-prep,1),flush=True)
    # Randomly reserve two separated subsets. Size follows availability, never recognition.
    assert len(chosen)>0
    rng.shuffle(chosen)
    hold=max(1,len(chosen)//4)
    sets={'next':chosen[:hold],'audit':chosen[hold:hold*2],'train':chosen[hold*2:]}
    data=dict(program=sha09(A/'reserve25.py'),prior=sha09(BK12),catalog=sha09(CAT),unassigned_products=len(names),
      rejected_proposals=dict(fail),sets=sets,seed=SEED25,
      note='One LDraw subassembly per additional product. No repeated canonical arrangement. No camera photographs. No pair changes based on appearance, task labels or a prediction.')
    print('new products',[(k,len(v))for k,v in sets.items()],fail,flush=True)
    frozen_file(EXTRA25,data)
@lru_cache(1)
def reserve25():
    x=read09(EXTRA25)
    assert x['program']==sha09(A/'reserve25.py')and x['prior']==sha09(BK12)
    previous,seen,shapes=existing25()
    groups=x['sets']
    for z,b in groups.items():
        for n in b:
            code=n['set'].split('-')[0]
            assert code not in seen and n['geometry']not in shapes
            seen.add(code);shapes.add(n['geometry'])
    return dict(train=previous['train']+groups['train'],dev=previous['dev'],audit=groups['audit'],next=groups['next'])
if __name__=='__main__':
    if not EXTRA25.exists():build25()
    print('total by role',[(s,len(g))for s,g in reserve25().items()])
