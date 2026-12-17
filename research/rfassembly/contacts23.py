"""Contact geometry checks on an authored reference. Approximate CAD, not proof of clutch power or photos."""
from layout23 import *
@lru_cache(180)
def plugs23(stem):
    alias={q['src']:q for q in docs23('part_aliases.json.xz')['rows']}
    catalog=nonofficial23()
    offset=np.zeros(3);mat=np.eye(3)
    if stem=='66897':
        # Existing tracker part matches a standard 1x2 plate for the two top studs and bottom antistuds.
        stem='3023b'
    if stem=='67687':stem='4600'
    if stem+'.dat'not in catalog:
        entry=alias[stem]
        stem=entry['dst'];offset=np.float64(entry['final_matrix_3x4'][:3]);mat=np.float64(entry['final_matrix_3x4'][3:]).reshape(3,3)
    data=catalog[stem+'.dat']
    out=[]
    for family in ('stud','hole'):
        for kind,lines in data.get(family,{}).items():
            for p in lines:
                d=(Z23(p[4])@X23(p[3]))[:,1]
                out.append((family,kind,mat@p[:3]+offset,mat@d))
    return out
def contacts23(rows):
    labels=defaultdict(list);out=[]
    for i,row in enumerate(rows,1):
        r=np.float64(row['rot']).reshape(3,3);p=np.float64(row['center'])
        for key,kind,x,d in plugs23(row['part']):
            n=r@d
            a=np.round(r@x+p,3)
            labels[tuple(a)].append((key,kind,i,n))
    for pos,uses in labels.items():
        for (k,t,i,d),(q,t2,j,n)in itertools.permutations(uses,2):
            if k=='stud'and q=='hole'and i!=j and d@n>.999:
                out.append(dict(stud=i,hole=j,from_type=t,to_type=t2,point=list(map(float,pos))))
    return out
def components23(n,edges):
    link={i:set()for i in range(1,n+1)}
    for i,j in edges:link[i].add(j);link[j].add(i)
    covered=set();groups=[]
    for i in link:
        if i in covered:continue
        group={i};queue=[i]
        while queue:
            for q in link[queue.pop()]-group:group.add(q);queue.append(q)
        covered|=group;groups.append(sorted(group))
    return sorted(groups,key=len,reverse=True)
def inspect23(rows):
    m=contacts23(rows)
    z=components23(len(rows),[(q['stud'],q['hole'])for q in m])
    print(len(rows),'parts',len(m),'possible mates',len(z[0]),'in largest direct stud group')
    print('apart',[[f"{i}:{rows[i-1]['part']}"for i in group]for group in z[1:]])
    return m
def geoms23(rows):
    shapes=[]
    for r in rows:
        v,t=raw23(r['design'])
        xyz=(v@np.float64(r['rot']).reshape(3,3).T+r['center']).round(4)
        tri=xyz[t]
        u=tri[:,1]-tri[:,0];w=tri[:,2]-tri[:,0]
        n=np.cross(u,w);s=np.linalg.norm(n,axis=1);keep=s>1.e-5
        tri=tri[keep];n=n[keep]/s[keep,None]
        shapes.append(SimpleNamespace(low=xyz.min(0),high=xyz.max(0),tri=tri,normal=n,
           amin=tri.min(1),amax=tri.max(1)))
    return shapes
def edge23(a,b,slack=.16):
    # Segment vs triangle crossings. Exclude tangential contacts, coplanar seams, stud tolerances and edge-on-edge.
    select=(a.amin<=b.high+.001).all(1)&(a.amax>=b.low-.001).all(1)
    sub=(b.amin<=a.high+.001).all(1)&(b.amax>=a.low-.001).all(1)
    ta=a.tri[select];tb=b.tri[sub];nb=b.normal[sub];lo=b.amin[sub];hi=b.amax[sub]
    if not len(ta)or not len(tb):return 0,0.
    points=[]
    count=0;depth=0.
    for i in range(0,len(ta),180):
        p=ta[i:i+180]
        # Orthogonal face tests use bounding interval overlap first.
        left=p.min(1);right=p.max(1)
        mask=(left[:,None,0]<=hi[:,0])&(right[:,None,0]>=lo[:,0])
        for j in (1,2):mask&=(left[:,None,j]<=hi[:,j])&(right[:,None,j]>=lo[:,j])
        ids,f=np.nonzero(mask)
        if not len(f):continue
        blocks=p[ids];face=tb[f]
        signed=np.einsum('ikj,ij->ik',blocks-face[:,:1],nb[f])
        idx,edge=np.nonzero((signed>slack)&(np.roll(signed,-1,axis=1)<-slack)|(signed< -slack)&(np.roll(signed,-1,axis=1)>slack))
        if not len(edge):continue
        left=signed[idx,edge];right=signed[idx,(edge+1)%3]
        p0=blocks[idx,edge];p1=blocks[idx,(edge+1)%3]
        q=p0+(p1-p0)*(left/(left-right))[:,None]
        tri=face[idx]
        edges=np.roll(tri,-1,axis=1)-tri
        distance=np.einsum('ikj,ij->ik',np.cross(edges,q[:,None,:]-tri),nb[f[idx]])/np.linalg.norm(edges,axis=2).clip(.0001)
        ok=distance.min(1)>.035
        if np.any(ok):
            count+=int(ok.sum())
            depth=max(depth,float(np.minimum(abs(left),abs(right))[ok].max()))
    return count,round(depth,4)
def clashes23(rows):
    s=geoms23(rows);out=[]
    for i,j in itertools.combinations(range(len(s)),2):
        a,b=s[i],s[j]
        overlap=np.minimum(a.high,b.high)-np.maximum(a.low,b.low)
        if overlap.min()<=.16:continue
        n,d=edge23(a,b);m,e=edge23(b,a)
        if n+m:
            out.append(dict(pair=[i+1,j+1],designs=[rows[i]['part'],rows[j]['part']],count=n+m,
                            edge_cross_distance=max(d,e),box_overlap=overlap.round(3).tolist()))
    return out
def print23(rows):
    inspect23(rows)
    trouble=clashes23(rows)
    print(len(trouble),'mesh warnings')
    for r in trouble[:30]:print(*r.values())
if __name__=='__main__':
    from helicopter23 import helicopter23
    print23(helicopter23().all)
