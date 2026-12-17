"""New 31146 manual views. Model building uses geometry only, not a test photograph."""
from pathlib import Path
import sys,hashlib,io,os,json,time,math
import numpy as np,cv2
from collections import Counter,defaultdict
A=Path(__file__).resolve().parent
P=A/'private'
S=P/'v67'
def sha(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def filehash(p):
    with p.open('rb')as f:
        h=hashlib.sha256()
        while a:=f.read(1048576):h.update(a)
        return h.hexdigest()
def write(p,b):
    assert p==p.resolve() and p.is_relative_to(P) and p.relative_to(P).parts[0] in {f'v{j}'for j in range(67,81)}
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if sha(b)!=filehash(p):raise ValueError('frozen output differs: '+p.name)
    else:
        with p.open('xb')as f:f.write(b)
def save(p,z):write(p,json.dumps(z,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False).encode('utf8'))
def archive(p,**kw):
    f=io.BytesIO();np.savez_compressed(f,**kw);write(p,f.getvalue())
def src(*names):return {q:filehash(A/(q+'.py')) for q in names}
def camera(g,rng,index):
    from draw32 import basis23,Rotation
    if index%7==6:
        r=Rotation.random(random_state=rng).as_matrix()
    else:
        a=rng.uniform(-180,180)
        r=basis23(a,-rng.uniform(5,74),rng.uniform(-15,15)).T
    r=np.float32(r)
    f=float(np.exp(rng.uniform(np.log(1.52),np.log(6.4))))
    xyz=g.x@r
    u=rng.uniform(.74,.95)
    t=np.float32([0.,0.,max(.61,np.max(np.ptp(xyz[:,:2],axis=0))*.5*f/u)])
    for i in range(7):
        q=xyz+t
        uv=q[:,:2]*(f/q[:,2:])
        lo=uv.min(0);hi=uv.max(0)
        t[:2]-=(lo+hi)*.5*(.93*t[2]/f)
        t[2]=np.clip(t[2]*(.32+.68*(hi-lo).max()*.5/u),.60,32.)
    return r,t,f
def count(g):
    # Balance ordinary transitions with larger jumps in complexity, including detached assemblies.
    return 14+int(g.count>30)*6+int(g.count>100)*8+int(g.count>=30 and len(g.added)>=8)*30
def draw(g,sid,i,mode):
    from sequence37 import layers35,lighting37,jpg37
    seed=671501+sid*10000+i*11+(5000 if mode=='dev'else 0)
    rng=np.random.default_rng(seed)
    r,t,f=camera(g,rng,i)
    layers=layers35(g,r,t,f)
    rgb=jpg37(lighting37(g,r,t,layers,layers.face[0],seed+18),int(rng.integers(66,99)))
    ids=layers.ids[0].astype('u2')
    assert 0<ids.max()<=g.count and ids.shape==(384,384)
    return dict(rgb=rgb,ids=ids,r=r,t=t,f=np.float32(f))
def manual():
    from books37 import book37,model37
    t=time.perf_counter();cv2.setNumThreads(1)
    keys=book37('build')
    save(S/'views.json',dict(keys=keys,ref=filehash(P/'v37/manual.json'),script=src('source67','sequence37','books37','peeling35'),train_camera_seed=671501,dev_offset=5000,public_photos=False))
    log={};hashes=set();sizes=Counter()
    for j,k in enumerate(keys):
        g=model37(k)
        for z,n in [('train',count(g)),('dev',4+int(g.count>=100)*2)]:
            path=S/'views'/z/(k+'.npz')
            if not path.is_file():
                samples=[draw(g,j,i,z)for i in range(n)]
                archive(path,**{b:np.stack([q[b]for q in samples])for b in samples[0]})
            with np.load(path,allow_pickle=False)as q:
                ims=q['rgb'];assert ims.shape==(n,384,384,3)
                for im in ims:
                    h=sha(im.tobytes());assert h not in hashes;hashes.add(h)
                sizes[z]+=n
                log[f'{z}/{k}']=dict(n=n,sha=filehash(path))
        if j%12==0 or j==95:print(j+1,'/96',dict(sizes),round(time.perf_counter()-t),'s',flush=True)
    save(S/'views/index.json',dict(n=sizes,files=log,unique=len(hashes)))
if __name__=='__main__':manual()
