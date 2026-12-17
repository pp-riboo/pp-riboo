"""Resolve indexed physical parts through the existing importer. No remote library or nested file access."""
from omrscan10 import *
from contextlib import contextmanager
import cv2
class Embedded(Importer):
    def __init__(self,blocks=None):
        self.sections=blocks or {}
        self.hashes={}
        self.parts=[]
        self.palette={k:(np.array(v)/255.).tolist()for k,v in library()[2].items()}
    def lines(self,ref):
        k=safe_name(ref)
        if k in self.sections:return self.sections[k]
        z,names,_=library()
        for name in ['ldraw/parts/'+k,'ldraw/p/'+k]:
            if name in names:
                raw=z.read(names[name]);self.hashes[k]=hashlib.sha256(raw).hexdigest()
                return raw.decode('utf-8-sig').splitlines()
        raise ValueError('unresolved physical dependency '+k)
def extract_local(name,sections=None):
    q=Embedded(sections)
    if not name.endswith('.dat'):raise ValueError('invalid physical reference')
    q.walk(name,np.eye(4),'16','ref',[])
    if len(q.parts)!=1 or not q.parts[0]['triangles']:raise ValueError('empty or complex geometry')
    p=q.parts[0]
    # Recover LDraw coordinates once. Apply the assembly transform before choosing the camera basis.
    xyz=np.float32(p['vertices']).reshape(-1,3)*np.float32([2500,-2500,2500])
    tri=np.int32(p['triangles']).reshape(-1,3)[::2].copy()
    if not np.isfinite(xyz).all()or len(tri)>100000:raise ValueError('part bounds')
    return xyz,tri
@lru_cache(220)
def local(name):return extract_local(name)
def part_xyz(row,embedded=None):
    v,tri=embedded[row['design']]if embedded and row['design'] in embedded else local(row['design'])
    w=v@np.float32(row['rot']).reshape(3,3).T+np.float32(row['center'])
    vertices=w*np.float32([.0004,-.0004,-.0004])
    rgb=np.float32(library()[2][str(row['color'])])
    return vertices,tri,rgb
def mesh_of(rows,fingerprint,embedded=None):
    result=[]
    for i,row in enumerate(rows,1):
        v,t,c=part_xyz(row,embedded)
        result.append((i,f'M{i:03}',row['design'],v,t,c))
    q=np.vstack([p[3]for p in result])
    return result,.5*(q.max(0)+q.min(0)),np.linalg.norm(np.ptp(q,axis=0)),fingerprint
def connected_boxes(rows):
    # Broad-phase adjacency filter only. Does not certify clutch power, stability or physical collision.
    lo=[];hi=[];total=0
    for part in rows:
        v,t,c=part_xyz(part)
        lo.append(v.min(0));hi.append(v.max(0));total+=len(t)
    if total>46000:return False
    lo=np.stack(lo);hi=np.stack(hi)
    d=np.maximum(lo[:,None],lo[None])-np.minimum(hi[:,None],hi[None])
    link=(d<=.00034).all(axis=-1)&((d<-.0008).sum(axis=-1)>=2)
    current={0}
    for _ in rows:
        more=set(np.flatnonzero(link[list(current)].any(axis=0)))
        if more<=current:break
        current|=more
    return len(current)==len(rows)
def canonical_poses(rows):
    # Include vertical assembly flip ambiguity only in the shape exclusion, never in the model.
    allreps=[]
    for _ in range(4):
        q=np.int32([[0,0,1],[0,1,0],[-1,0,0]])
        rows=[dict(r,center=(q@np.float64(r['center'])).round(4).tolist(),
            rot=(q@np.float64(r['rot']).reshape(3,3)).round(4).reshape(-1).tolist())for r in rows]
        centers=np.float64([r['center']for r in rows]);centers-=centers.min(0)
        allreps.append(tuple(sorted((r['design'],*np.rint(c*100).astype(int).tolist()) for r,c in zip(rows,centers))))
    return hashlib.sha256(repr(min(allreps)).encode()).hexdigest()
@contextmanager
def adapted(name,data):
    import parts09
    original=parts09.from_source
    try:
        parts09.from_source=lambda k:data if k==name else original(k)
        yield
    finally:parts09.from_source=original
def car_section():
    index,row=next((i,r)for i,r in every()if r['set_num']=='76897-1')
    assert index==1310 and row['mpd_content'].startswith('0 FILE 76897 - Main.ldr')
    sections=split_model(row['mpd_content'])
    parts=[];included={}
    def read(k,parent,offset,color,path,branch):
        assert k in sections and len(path)<10 and len(parts)<400
        step=1
        for j,line in enumerate(sections[k]):
            f=line.split()
            if not f:continue
            if f[:2]in (['0','STEP'],['0','ROTSTEP']):step+=1
            if f[0]=='0':continue
            assert f[0]=='1'
            ref,col,x,m=parse_row(line)
            world=parent@m
            v=offset+parent@x
            assert transform_ok(world)
            if col=='16':col=color
            unit=path+[step]
            if ref.endswith('.ldr'):
                read(ref,world,v,col,unit,branch+[j]);continue
            if ref in sections and ref not in included:included[ref]=extract_local(ref,sections)
            assert col in library()[2]
            parts.append(dict(design=ref,color=int(col),center=v.tolist(),rot=world.flatten().tolist(),
                              route=unit,tree=branch+[j],id=len(parts)+1))
    read('76897 - car.ldr',np.eye(3),np.zeros(3),'4',[],[])
    assert not any('pilot' in p['design'] for p in parts)
    return parts,included
def read_car():
    parts,e=car_section()
    data=mesh_of(parts,signature(parts),e)
    print('audi',len(parts),sum(len(p[4])for p in data[0]),len(e),'diag mm',round(data[2]*1000,1),flush=True)
    for step in [50,52,53]:
        print(step,[(p['id'],p['design'])for p in parts if p['route'][0]==step])
    return parts,e,data
if __name__=='__main__':read_car()
