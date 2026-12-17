"""Generate candidate insertion directions from the authored stud graph. Disallow conflicting directions and obstructed approaches."""
from assembly23 import *
from contacts23 import geoms23,edge23,plugs23
from time import perf_counter
KIND23=S23/'directions.json'
def marked23(c):
    assert 0<len(c.current)<=len(c.rows)
    return set(c.current)
def bundle23(c,studs):
    # Slots added in the same step that already connect to one another move as one subassembly.
    cur=marked23(c)
    edges=[(q['stud'],q['hole'])for q in studs if q['stud']in cur and q['hole']in cur]
    return [q for q in components23(len(c.rows),edges)if q[0]in cur]
def directions23(rows,q):
    stud=rows[q['stud']-1]
    v=np.float64(stud['rot']).reshape(3,3)
    dirs=[]
    for field,name,x,axis in plugs23(stud['part']):
        if field=='stud'and name==q['from_type']and np.max(abs(v@x+stud['center']-q['point']))<.006:
            dirs.append(v@axis)
    assert len(dirs)==1
    return dirs[0]
def masked23(row):
    return row['source']!='ldraw'or bool(row.get('caution'))
def shifted23(m,shift):
    return SimpleNamespace(low=m.low+shift,high=m.high+shift,tri=m.tri+shift,normal=m.normal,
              amin=m.amin+shift,amax=m.amax+shift)
def hit23(a,b):
    if np.min(np.minimum(a.high,b.high)-np.maximum(a.low,b.low))<=.16:return False
    return bool(edge23(a,b)[0]or edge23(b,a)[0])
def move23(c,g,edges,group):
    rows=c.rows
    z=dict(indices=group,slots=[rows[i-1]['uid']for i in group])
    def skip(reason):return dict(z,mode='still',reason=reason)
    if sum(masked23(rows[i-1])for i in group):return skip('check_fit')
    axes=[]
    for edge in edges:
        a,b=edge['stud'],edge['hole']
        if (a in group)==(b in group):continue
        assert (a in marked23(c))!=(b in marked23(c))
        fixed_id=b if a in group else a
        if masked23(rows[fixed_id-1]):return skip('unverified_base')
        delta=directions23(rows,edge)
        axes.append(delta if a in group else -delta)
    if not axes:return skip('no_stud_anchor')
    direction=axes[0].round(8)
    if np.any(np.float64(axes)@direction<.99999):return skip('conflicting_normals')
    if np.max(np.abs(direction))<.99999:return skip('non_axial_fit')
    axis=int(np.argmax(abs(direction)))
    a=min(g[i-1].low[axis]for i in group);b=max(g[i-1].high[axis]for i in group)
    length=int(np.clip(np.ceil((b-a+10.)/4.)*4.,32,124))
    delta=direction*length
    # Static rest state and a regular 2-LDU sweep with denser final 4 LDU. Not continuous solid collision checking.
    distances=np.r_[np.arange(0,4,.5),np.arange(4,length+1,2)]
    candidates=[]
    for i in group:
        pos=g[i-1]
        low=pos.low+np.minimum(delta,0.)
        high=pos.high+np.maximum(delta,0.)
        for j,m in enumerate(g,1):
            if j not in group and np.min(np.minimum(high,m.high)-np.maximum(low,m.low))>.16:
                candidates.append((i,j))
    for d in distances:
        moved={}
        for i,j in candidates:
            if i not in moved:moved[i]=shifted23(g[i-1],direction*d)
            if hit23(moved[i],g[j-1]):return skip('surface_crossing')
            if d==length and np.min(np.minimum(moved[i].high,g[j-1].high)-np.maximum(moved[i].low,g[j-1].low))>.16:
                return skip('unclear_start')
    return dict(z,mode='approach',outward_ldu=delta.tolist(),paired=len(axes),samples=len(distances),obstacles=len(candidates))
def plan23(c):
    edges=contacts23(c.rows)
    g=geoms23(c.rows)
    steps=bundle23(c,edges)
    vals=[move23(c,g,edges,group)for group in steps]
    assert sorted(j for q in vals for j in q['indices'])==sorted(c.current)
    return vals
def paths23():
    assert read09(GEOMETRY23)==site23()
    tick=perf_counter();out={}
    for j,k in enumerate(keys23(),1):
        out[k]=plan23(package23(k))
        if j%16==0:print('checked',j,'stages',round(perf_counter()-tick,1),'s',flush=True)
    stats=Counter(q.get('reason','approach')for entry in out.values()for q in entry)
    amount=sum(any(q['mode']=='approach'for q in seq)for seq in out.values())
    complete=sum(all(q['mode']=='approach'for q in seq)for seq in out.values())
    data=dict(geometry=sha09(GEOMETRY23),program=sha09(A23/'route23.py'),paths=out,summary=dict(stats),
         any_direction=amount,every_added_group=complete,approval=False,
         note='Only an illustrative approach to the assembled location. Sparse intersection tests do not certify continuous clearance, part fit, strength or a photographed placement.')
    frozen_file(KIND23,data)
    print('approach',amount,'all groups',complete,'of',len(out),stats,flush=True)
    for k in ('truck-11','truck-40'):print(k,[(z['mode'],z.get('outward_ldu'))for z in out[k]])
@lru_cache(1)
def paths_locked23():
    r=read09(KIND23)
    assert r['geometry']==sha09(GEOMETRY23)and r['program']==sha09(A23/'route23.py')
    return r
if __name__=='__main__':paths23()
