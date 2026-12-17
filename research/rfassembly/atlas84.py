"""Prepare a compact view atlas solely from the CAD available inside the preview.
Camera axes are x right, y down, z away. The Unity y coordinate is reflected once."""
from mobile84 import new84,json84,M,A,P,rd,filehash,sha,src,init82
from geometry29 import normalized29,raster29
from functools import lru_cache
import numpy as np,cv2,gzip,io,struct,time,sys
from concurrent.futures import ProcessPoolExecutor
W=A.parents[1]
OLD=W/'tmp/u81/Assets/Yaneodo/Resources/AssemblyParts.bytes'
NEW=P/'v81/assembly/Reference.bytes'
BOOK=P/'v81/assembly/Bindings.json'
D=M/'atlas'
SIZE=32
DIRECTIONS=[(a,b)for b in (-65,-39,-13,13,39,65)for a in range(0,360,15)]+[(0,-90),(0,90)]
def camera84(yaw,pitch):
    a,b=np.radians([yaw,pitch]);c,s=np.cos(a),np.sin(a);v,w=np.cos(b),np.sin(b)
    return np.float32([[c,-s*w,s*v],[0,v,w],[-s,-c*w,c*v]])
@lru_cache(2)
def pieces84(ref):
    path=NEW if ref else OLD
    assert path.resolve()==path
    f=io.BytesIO(gzip.decompress(path.read_bytes())if ref else path.read_bytes())
    def n():return struct.unpack('<i',f.read(4))[0]
    def key():return f.read(n()).decode('ascii')
    assert f.read(4)==b'RBP1';parts=[];table={}
    for i in range(n()):
        size=n();end=size+f.tell()
        name=key().split('.')[0]
        color=np.array(struct.unpack('<fff',f.read(12)))
        v=n();t=n()
        xyz=np.frombuffer(f.read(4*v),'<f4').reshape(-1,3)*np.float32([1,-1,1])
        tri=np.frombuffer(f.read(t*4),'<i4').reshape(-1,3)
        assert f.tell()==end and tri.max()<len(xyz)and tri.min()>=0
        parts.append((name,color*255,xyz,tri))
    for _ in range(n()):
        name=key();table[name]=[n()for _ in range(n())]
    assert not f.read(1)
    return parts,table
@lru_cache(1)
def stages84():
    return list(pieces84(True)[1])+[k for k in pieces84(False)[1]if k.startswith(('car-','comet-'))]
@lru_cache(3)
def shape84(key):
    ref=key.startswith(('truck-','helicopter-'))
    parts,table=pieces84(ref)
    tags=table[key]
    names=[''];xyz=[];tris=[];own=[];colors=[[0,0,0]];off=0
    for j,t in enumerate(tags):
        name,c,v,idx=parts[abs(t)-1]
        names.append(name);colors.append(c);xyz.append(v);tris.append(idx+off);off+=len(v);own.append(np.full(len(idx),j+1,'i'))
    palette=np.clip(np.float32(colors),0,255)
    owner=np.concatenate(own)
    g=normalized29(np.concatenate(xyz),np.concatenate(tris),owner,palette[owner])
    g.palette=palette;g.count=len(tags);g.added=np.where(np.int32(tags)>0)[0]+1;g.design=names;g.name=key
    assert 0<g.count<=512 and len(g.added)>0
    if ref:
        item=next(q for q in rd(BOOK)['items']if q['stage']==key)
        assert list(g.added)==item['slots']and [names[j]for j in g.added]==item['parts']
        g.skip=np.asarray(item['uncertain'],bool)
    else:g.skip=np.zeros(len(g.added),bool)
    return g
def render84(g,r,t,f,size=32):
    face=raster29(g,r,t,size,f)
    mask=face>=0
    ids=np.where(mask,g.owner[face],0).astype('<u2')
    y,x=np.where(mask)
    fs=face[y,x];v=g.x[g.t[fs,0]]@r
    q=np.column_stack([(x+.5-.5*size)/(.5*size*f),(y+.5-.5*size)/(.5*size*f),np.ones(len(x))])
    normal=g.norm[fs]@r
    den=(normal*q).sum(-1)
    d=((v+t)*normal).sum(-1)/np.where(abs(den)<1e-8,1.,den)-t[2]
    d=np.where(abs(d)>.56,v[:,2],d)
    depth=np.zeros((size,size),'u1')
    depth[y,x]=np.rint(d*220+128).clip(1,255).astype('u1')
    return ids,depth
def view84(g,angles):
    r=camera84(*angles)
    v=g.x@r
    lo=np.min(v,axis=0);hi=np.max(v,axis=0)
    t=np.float32([0,0,2.25]);f=3.
    for _ in range(3):
        q=(v[:,:2]+t[:2])/(v[:,2:]+t[2])
        a=np.min(q,axis=0);b=np.max(q,axis=0)
        t[:2]-=.5*t[2]*(a+b)
        f=1.79/float((b-a).max())
    ids,z=render84(g,r,t,f)
    assert ids.max()and np.count_nonzero(ids)>6
    meta=np.float32([*r.reshape(-1),*t,f])
    return meta,ids,z
def make84(key):
    g=shape84(key);dest=D/(key+'.bytes')
    if not dest.exists():
        frames=[view84(g,ang)for ang in DIRECTIONS]
        assert len(frames)==146 and g.count==len(g.palette)-1
        data=b'RBA4'+struct.pack('<iii',len(frames),g.count,SIZE)
        data+=g.palette.astype('<f4').tobytes()
        for m,ix,z in frames:data+=m.astype('<f4').tobytes()+ix.tobytes()+z.tobytes()
        new84(dest,gzip.compress(data,5,mtime=0))
    raw=gzip.decompress(dest.read_bytes())
    assert len(raw)==16+(g.count+1)*12+(52+SIZE*SIZE*3)*len(DIRECTIONS)
    return dict(stage=key,n=g.count,added=g.added.tolist(),vertices=len(g.x),triangles=len(g.t),views=len(DIRECTIONS),size=dest.stat().st_size,sha=filehash(dest))
def generate84(workers):
    init82();keys=stages84();assert len(keys)==len(set(keys))==123
    spec=dict(src=src('atlas84','geometry29'),inputs=[filehash(p)for p in [OLD,NEW,BOOK]],keys=keys,directions=[list(a)for a in DIRECTIONS])
    json84(D/'plan.json',spec)
    start=time.perf_counter();summary=[]
    with ProcessPoolExecutor(workers,initializer=init82)as pool:
        for row in pool.map(make84,keys):
            summary.append(row)
            if len(summary)%6==0 or len(summary)==1:print('atlas',len(summary),row['stage'],row['triangles'],'triangles',int(time.perf_counter()-start),'s',flush=True)
    json84(D/'sealed.json',dict(plan=filehash(D/'plan.json'),rows=summary))
    print('Atlas bytes',sum(v['size']for v in summary),'poses',sum(v['views']for v in summary))
if __name__=='__main__':generate84(int(sys.argv[1]))
