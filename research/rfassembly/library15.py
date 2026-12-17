"""Neutral geometry bank, independent of all camera answers. Shoot CAD and an RGB assembly in different views."""
from phone15 import *
from bank12 import groups12,BK12
from scopecam11 import mesh_of,handed11
from functools import lru_cache
from time import perf_counter
import generate as gr
REF15=S15/'models'
VIEW15=np.float32([[a+(15 if e==0 else 0),e,0]for e in (-48,0,48)for a in range(0,360,60)])
def matrix15(ang):
    a,e,r=np.deg2rad(np.array(ang).T)
    ca,sa,ce,se,cr,sr=np.cos(a),np.sin(a),np.cos(e),np.sin(e),np.cos(r),np.sin(r)
    i=np.stack([-sa,ca,np.zeros_like(a)],-1)
    j=np.stack([-ca*se,-sa*se,ce],-1)
    k=np.stack([ca*ce,sa*ce,se],-1)
    return np.stack([i*cr[...,None]+j*sr[...,None],j*cr[...,None]-i*sr[...,None],k],-1)
def reference15():
    return dict(geometry=sha09(BK12),scope=sha09(BOOK15),files={k:sha09(A/k)for k in ('library15.py','bank12.py','scopecam11.py')},
        selection='Every 12 train and dev geometry plus the pre-designated smartphone splits. All prompts are grayscale 3D geometry, no product labels.')
@lru_cache(3)
def entities15(split):
    book=verified15()
    if split=='test':
        assert LOCK15.is_file()
        return [('scan',n)for n in sorted(book['images'])]
    assert split in ('train','dev')
    return [('scan',n)for n in book['development'][split]]+[('omr',i)for i in range(len(groups12()[split]))]
def readmesh15(name):
    assert name in verified15()['images']and LOCK15.is_file()
    path=SRC15/name/'mesh/gt_mesh.ply'
    raw=path.read_bytes()
    assert valid(raw,ROWS['test/'+name+'/mesh/gt_mesh.ply'])
    start=raw.index(b'end_header\n')+11
    h=[s for s in raw[:start].decode('ascii').splitlines()if not s.startswith('comment')]
    v=int(h[2].split()[-1]);t=int(h[-3].split()[-1])
    assert h==['ply','format binary_little_endian 1.0',f'element vertex {v}',
        *['property float '+k for k in ['x','y','z','nx','ny','nz']],f'element face {t}','property list uchar int vertex_indices','end_header']
    xyz=np.frombuffer(raw,dtype='<f4',offset=start,count=v*6).reshape(-1,6)[:,:3]
    tri=np.frombuffer(raw,dtype=[('size','u1'),('ix','<i4',3)],offset=start+24*v,count=t)
    assert np.isfinite(xyz).all()and (tri['size']==3).all()and 0<=tri['ix'].min()<=tri['ix'].max()<v
    return xyz.copy()*1000.,tri['ix'].copy()
def mesh15(split,i):
    family,item=entities15(split)[i]
    if family=='scan':
        if split=='test':
            v,t=readmesh15(item);pal=None
        else:
            assert item in verified15()['development'][split]
            v,t,_=scan(item);pal=None
        mid=(v.min(0)+v.max(0))*.5
        scale=np.linalg.norm(np.ptp(v,axis=0))
        xyz=((v-mid)/scale).astype('f')[t]
        owner=None
    else:
        r=groups12()[split][item]
        parts,mid,diameter,_=handed11(mesh_of(r['part'],r['geometry']))
        xyz=np.concatenate([((v-mid)/diameter)[t][:,:,[0,2,1]]for j,n,d,v,t,c in parts]).astype('f')
        owner=np.concatenate([np.full(len(t),j,'u1')for j,n,d,v,t,c in parts])
        pal=np.float32([[0,0,0]]+[block[-1]for block in parts])/255.
    assert 0<len(xyz)<5000000 and np.all(np.isfinite(xyz))
    return xyz,owner,pal
def view15(mesh,ang,width,distance=3.1,missing=None,colored=False):
    xyz,owner,pal=mesh
    camera=matrix15(np.float32(ang)).astype('f')
    pts=(xyz.reshape(-1,3)@camera).reshape(xyz.shape)
    depth=1./(distance-pts[:,:,2])
    xy=pts[:,:,:2]*depth[:,:,None]*np.float32([1,-1])
    lo=xy.min((0,1));hi=xy.max((0,1))
    px=(.5+.86*(xy-.5*(lo+hi))/np.max(hi-lo))*width
    n=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
    n=n/np.linalg.norm(n,axis=1,keepdims=True).clip(min=1.e-10)
    # Correct normals towards viewing camera to neutralize historical face windings.
    n[n[:,2]<0]*=-1.
    light=n@np.float32([-.49,.61,.62])
    term=(.65+.36*light).clip(.26,1.1)
    if colored:
        assert pal is not None
        rgb=pal[owner] if len(pal)>1 else pal
        pixels=np.uint8((255*term[:,None]*rgb+42*light[:,None].clip(0,1)**18).clip(2,255))
    else:
        value=(term*190+25*light.clip(0,1)**18).clip(3,255).astype('u1')
        pixels=np.repeat(value[:,None],3,axis=1)
    if missing is not None:
        sel=owner!=missing
        px=px[sel];pixels=pixels[sel];depth=depth[sel]
    return gr.depth.render(width,px,depth,pixels,0)
def modelbank15(split,i):
    f=REF15/split/f'{i:03}.npz'
    if not f.is_file():
        mesh=mesh15(split,i)
        refs=np.stack([view15(mesh,a,144)[:,:,0]for a in VIEW15])
        assert refs.shape==(18,144,144)and all((v>0).any()for v in refs)
        fields={'ref':refs}
        if entities15(split)[i][0]=='omr':
            rng=np.random.default_rng(PLAN15['seed']+32*i+(0 if split=='train'else 100000))
            images=[]
            for j in range(10):
                az=rng.uniform(-180,180)
                tilt=rng.uniform(6,76)if j%4 else rng.uniform(-70,5)
                roll=rng.uniform(-38,38)
                gap=int(rng.integers(1,len(mesh[2])))if j%3==2 else None
                images.append(view15(mesh,(az,tilt,roll),248,rng.uniform(1.92,4.65),gap,True))
            fields['renders']=np.stack(images)
        with f.open('xb')as out:np.savez(out,**fields)
    with np.load(f,allow_pickle=False)as arc:
        assert arc['ref'].shape==(len(VIEW15),144,144)
        if entities15(split)[i][0]=='omr':assert arc['renders'].shape==(10,248,248,3)
    return sha09(f)
def create15(splits):
    cv2.setNumThreads(1)
    frozen_file(REF15/'basis.json',reference15())
    for group in splits:
        entries=entities15(group)
        t=perf_counter();cache=[]
        (REF15/group).mkdir(parents=True,exist_ok=True)
        for i,item in enumerate(entries):
            cache.append(modelbank15(group,i))
            if i==0 or (i+1)%50==0:print('mesh views',group,i+1,len(entries),round(perf_counter()-t,2),flush=True)
        frozen_file(REF15/(group+'.json'),dict(basis=sha09(REF15/'basis.json'),entries=cache))
        print('ready',group,len(cache),round(perf_counter()-t,2),flush=True)
@lru_cache(3)
def visual15(split):
    d=read09(REF15/(split+'.json'))
    assert d['basis']==sha09(REF15/'basis.json')and read09(REF15/'basis.json')==reference15()
    assert len(d['entries'])==len(entities15(split))
    return d['entries']
def bank15(split,i):
    path=REF15/split/f'{i:03}.npz'
    assert sha09(path)==visual15(split)[i]
    with np.load(path,allow_pickle=False)as d:return dict(d)
if __name__=='__main__':create15(sys.argv[1:])
