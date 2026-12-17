"""Adjacent layers must share at least one stud. Metadata and synthetic geometry only."""
from source10 import *
from parts09 import pools,families,mesh_pixels,from_source
U=T/'small'
N0={k:len(v)for k,v in pools.items()}
def graph(bs):
    cells={}
    for j,(a,b,x,y,z) in enumerate(bs):
        for t in range(x,x+a):
            for u in range(y,y+b):
                assert (t,u,z)not in cells
                cells[t,u,z]=j
    adj=[set()for _ in bs]
    for (x,y,z),i in cells.items():
        j=cells.get((x,y,z+1))
        if j is not None:adj[i].add(j);adj[j].add(i)
    return adj
def connected(bricks):
    adj=graph(bricks)
    visited=set();todo=[0]
    while todo:
        j=todo.pop()
        if j in visited:continue
        visited.add(j);todo.extend(adj[j]-visited)
    return len(visited)==len(adj)
def canonical(bricks):
    keys=[]
    for _ in range(4):
        x0,y0,z0=(min(r[j]for r in bricks)for j in (2,3,4))
        keys.append(tuple(sorted((a,b,x-x0,y-y0,z-z0)for a,b,x,y,z in bricks)))
        bricks=[[b,a,y,-x-a,z]for a,b,x,y,z in bricks]
    return hashlib.sha256(repr(min(keys)).encode()).hexdigest()
def neighborhood(seq,rng,size):
    adj=graph(seq)
    start=int(rng.integers(len(seq)))
    included=[start];front=set(adj[start])
    while len(included)<size and front:
        options=sorted(front)
        if rng.random()<.6:
            # Prefer a support near an already connected part to keep the assembly compact.
            def metric(i):
                _,_,x,y,h=seq[i]
                return ((x-seq[start][2])**2+(y-seq[start][3])**2)*.04+abs(h-seq[start][4])*.4+rng.random()
            j=min(options,key=metric)
        else:j=int(rng.choice(options))
        included.append(j)
        front=(front|adj[j])-set(included)
    if len(included)<size:return []
    return [seq[j]for j in included]
def create_cohorts():
    assert not (U/'model-lock.json').exists()
    seed=read09(A/'smallplan10.json')['seed']
    used=set();origin=set();groups={}
    old={}
    for scope in ('train','dev','test'):
        keys=[k for k in families(scope) if k.startswith('shape_')]
        intact=[pools[scope][int(k.split('_')[2])]['bricks'][:int(k.split('_')[3])]for k in keys]
        old[scope]=dict(total=len(keys),connected=sum(connected(bs) for bs in intact),
            first_pair_linked=sum(connected(bs[:2])for bs in intact))
        used.update(map(canonical,intact))
    for j,(scope,take) in enumerate(zip(('train','dev','test'),(96,16,28))):
        sources=pools[scope]
        rng=np.random.default_rng(seed+j*927)
        candidates=[]
        for ix in rng.permutation(len(sources)):
            entry=sources[ix]
            if entry['hash']in origin or any(any(q['hash']==entry['hash']for q in lab)for other,lab in pools.items()if other!=scope):continue
            size=3+len(candidates)%10
            for rep in range(40):
                bs=neighborhood(entry['bricks'],rng,size)
                if not bs or canonical(bs)in used:continue
                assert connected(bs)
                digest=canonical(bs)
                used.add(digest);origin.add(entry['hash'])
                mono=int(len(candidates)%5==4)
                name=f"shape_{scope}_{N0[scope]+len(candidates)}_{size}_{mono}_{seed+len(candidates)+j*4000}"
                candidates.append(dict(hash=digest,bricks=bs,original=entry['hash'],index=int(ix),key=name))
                break
            if len(candidates)>=take:break
        assert len(candidates)==take
        groups[scope]=candidates
    frozen_file(U/'groups.json',dict(groups=groups,old=old,code=sha09(A/'connected10.py'),protocol=sha09(A/'smallplan10.json')))
    print('previous',old,flush=True)
    print('new',[(k,len(v))for k,v in groups.items()],flush=True)
def mount_connected():
    records=read09(U/'groups.json')
    assert records['code']==sha09(A/'connected10.py') and records['protocol']==sha09(A/'smallplan10.json')
    # Extend the source list in this Python process alone. Never rewrite the cached public source.
    for split,entries in records['groups'].items():
        if len(pools[split])==N0[split]:
            assert all(connected(v['bricks']) and canonical(v['bricks'])==v['hash']for v in entries)
            pools[split].extend(entries)
        assert pools[split][N0[split]:]==entries
    return records['groups']
def small_keys(split):
    if split=='test':assert (U/'model-lock.json').is_file()
    sets=mount_connected()
    original={'train':[f'car-step-{i:02}' for i in range(2,22)],
              'dev':[f'comet-step-{i:02}' for i in range(2,6)],
              'test':['truck31146-step-02','truck31146-step-03','truck31146-repair-11','truck31146-repair-40']}
    return original[split]+[r['key']for r in sets[split]]
if __name__=='__main__':
    if not (U/'groups.json').exists():create_cohorts()
    for split in ['train','dev']:
        xs=small_keys(split)
        print(split,len(xs),[len(mesh_pixels(n)[2])-1 for n in xs[-4:]])
