"""Product- and placement-disjoint OMR extension with initial connector checks."""
from catalog39 import *
from contacts23 import plugs23,raw23
from functools import lru_cache
import hashlib,itertools
RANK39=S39/'reserve.json'
REASON39=dict(seed=390733,maximum=120,budget=132000,fresh_train=.52,fresh_dev=.16,fresh_test=.32,min_pairs=2,
  allocation='One construction per eligible product. Reject repeated layouts, repeated inventory, empty or non-finite meshes, disconnected bounding boxes, changing license and unverified proxies. Require at least two identifiable stud/anti contacts. Partition new product IDs by size only, before generating errors. Existing training products remain in training.',
  limitation='Bounding box adjacency plus two recognized mates does not certify physical buildability. Internal tests in the existing project only. Roles make no claim about other pretraining sources.')
def reservation39():
    assert read09(PLAN39)==policy39()
    return dict(choices=REASON39,prior=sha09(PLAN39),catalog=sha09(TABLE39),code=codes24('reserve39 catalog39 contacts23 connect23 layout23'))
def inventorykey39(row):
    return tuple(sorted(Counter(q['design']for q in row['part']).items()))
@lru_cache(None)
def connectors39(key):
    try:return tuple(plugs23(key[:-4]))
    except (KeyError,IndexError,TypeError,ValueError):return ()
def placement39(r):
    return np.float64(r['rot']).reshape(3,3),np.float64(r['center'])
def pins39(r):
    a,z=placement39(r)
    return [(sex,kind,a@p+z,a@axis)for sex,kind,p,axis in connectors39(r['design'])]
def bonds39(rows):
    sites=defaultdict(list);pairs=[]
    for k,r in enumerate(rows,1):
        for gender,name,p,n in pins39(r):
            sites[tuple(np.round(p,3))].append((gender,name,k,n))
    for p,values in sites.items():
        for (s,t,a,q),(u,w,b,r)in itertools.permutations(values,2):
            if s=='stud'and u=='hole'and a!=b and np.dot(q,r)>.999:
                pairs.append((a,b,list(map(float,p)),t,w))
    return pairs
def geometry39(row):
    left=[];right=[];size=0
    if len(row['part'])>REASON39['maximum']:return 'length'
    for r in row['part']:
        if r['design']in ['66897.dat','67687.dat']:return 'proxy'
        a,x=placement39(r)
        try:v,t=raw23(r['design'])
        except (KeyError,IndexError,AssertionError,UnicodeError,RecursionError,ValueError,TypeError):return 'mesh'
        size+=len(t)
        if size>REASON39['budget']:return 'triangles'
        xyz=v@a.T+x
        if not np.isfinite(xyz).all():return 'finite'
        left.append(xyz.min(0));right.append(xyz.max(0))
    l,h=np.stack(left),np.stack(right)
    if np.max(h.max(0)-l.min(0))>1600:return 'extent'
    overlap=np.minimum(h[:,None],h[None])-np.maximum(l[:,None],l[None])
    joined=(overlap>=-.32).all(-1)&((overlap>.45).sum(-1)>=2)
    seen=np.zeros(len(h),bool);seen[0]=True
    for _ in range(len(h)):
        fresh=seen|joined[seen].any(0)
        if np.array_equal(seen,fresh):break
        seen=fresh
    if not seen.all():return 'disconnected'
    matches=bonds39(row['part'])
    if len(matches)<REASON39['min_pairs']:return 'insufficient_contacts'
    return dict(faces=size,mates=len(matches))
def assign39():
    rows=read09(TABLE39)
    assert rows['policy']==sha09(PLAN39)
    options=defaultdict(list)
    for i,m in enumerate(rows['records']):options[product27(m)].append((i,m))
    seen,geometry,existing=held39()
    known=reserve25()
    occupations={inventorykey39(item)for v in known.values()for item in v}
    priorities=sorted(options)
    rng=np.random.default_rng(REASON39['seed']);rng.shuffle(priorities)
    entries=[];fail=Counter();tic=perf_counter()
    for j,n in enumerate(priorities):
        demand=int(rng.choice([26,34,45,55,67,84,101]))
        candidates=sorted(options[n],key=lambda x:abs(len(x[1]['part'])-demand)-4.*x[1]['nested'])
        for i,row in candidates:
            if row['geometry']in geometry or inventorykey39(row)in occupations:
                fail['repeat']+=1;continue
            result=geometry39(row)
            if isinstance(result,str):
                fail[result]+=1;continue
            assert (n in existing if row['role']=='train'else n not in seen)
            assert row['geometry']==canonical_poses(row['part'])
            entries.append(dict(index=i,product=n,count=len(row['part']),geometry=row['geometry'],before=row['role'],nested=row['nested'],**result))
            geometry.add(row['geometry']);occupations.add(inventorykey39(row));break
        if (j+1)%90==0:print('checking',j+1,'/',len(priorities),'passed',len(entries),int(perf_counter()-tic),'s',flush=True)
    groups={'train':[r for r in entries if r['before']=='train'],'dev':[],'test':[]}
    for lo,hi in ((12,25),(25,45),(45,65),(65,121)):
        items=[r for r in entries if r['before']=='unused'and lo<=r['count']<hi]
        rng.shuffle(items)
        end=round(REASON39['fresh_test']*len(items));next_cut=end+round(REASON39['fresh_dev']*len(items))
        groups['test'].extend(items[:end]);groups['dev'].extend(items[end:next_cut]);groups['train'].extend(items[next_cut:])
    report={}
    for name,group in groups.items():
        rng.shuffle(group)
        report[name]=dict(products=len(group),new=sum(v['before']=='unused'for v in group),nested=sum(v['nested']for v in group),
           over50=sum(v['count']>50 for v in group),parts=sum(v['count']for v in group),min_size=min(v['count']for v in group),max_size=max(v['count']for v in group))
    assert len(entries)==len({v['product']for g in groups.values()for v in g})==len({v['geometry']for g in groups.values()for v in g})
    frozen_file(RANK39,dict(book=reservation39(),sets=groups,skipped_candidates=dict(fail),summary=report))
    print('reserved',report,'reasons',dict(fail),flush=True)
@lru_cache(1)
def choices39():
    gate=read09(RANK39)
    assert gate['book']==reservation39()
    items=read09(TABLE39)['records']
    forms=set();numbers=set();bom=set()
    packed={}
    for name,group in gate['sets'].items():
        data=[]
        for q in group:
            item=items[q['index']]
            assert item['geometry']==q['geometry']and product27(item)==q['product']
            assert q['product']not in numbers and q['geometry']not in forms and inventorykey39(item)not in bom
            if name!='train':assert item['role']=='unused'
            forms.add(q['geometry']);numbers.add(q['product']);bom.add(inventorykey39(item));data.append(item)
        packed[name]=data
    return packed
if __name__=='__main__':
    if not RANK39.exists():assign39()
    print({k:len(v)for k,v in choices39().items()},flush=True)
