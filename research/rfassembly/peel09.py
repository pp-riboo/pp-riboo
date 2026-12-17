"""Rasterize the visible surface and the next DIFFERENT part, without identifying a suspected part in advance."""
from sources09 import *
from parts09 import mesh_pixels,gen,load_group,families,clouds
from refine09 import template9,rotation,project,gpu9,torch
from register09 import load_reg
from functools import lru_cache
import atexit,struct,os,subprocess
L9=D9/'layers'
L9.mkdir(exist_ok=True)
WORK=L9/'Peel09.exe'
stream=None
def build():
    src=A/'Peel09.cs'
    lock=L9/'compiler.json'
    if not WORK.exists():
        csc=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
        subprocess.run([str(csc),'/nologo','/optimize+','/out:'+str(WORK),str(src)],check=True)
        save09(lock,dict(source=sha09(src),binary=sha09(WORK)))
    assert read09(lock)==dict(source=sha09(src),binary=sha09(WORK))
def close():
    global stream
    if stream is not None:
        stream.stdin.close();stream.wait(timeout=10);stream=None
atexit.register(close)
def raster9(xyz,attrs,size):
    global stream
    assert 8<=size<=512 and xyz.shape==(len(attrs),3,3) and attrs.shape[1]==3
    assert len(attrs) in range(1,500001) and attrs[:,0].min()>0 and np.isfinite(xyz).all()
    if stream is None:
        build()
        stream=subprocess.Popen([str(WORK)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    stream.stdin.write(struct.pack('<ii',size,len(attrs)))
    stream.stdin.write(np.ascontiguousarray(xyz,dtype='<f4').tobytes())
    stream.stdin.write(np.ascontiguousarray(attrs,dtype='uint8').tobytes())
    stream.stdin.flush()
    data=stream.stdout.read(size*size*6)
    if len(data)!=size*size*6:raise IOError('incomplete two-layer rendering')
    return np.frombuffer(data,'uint8').reshape(size,size,6)
@lru_cache(2)
def surfaces(key):
    v,t,c,ids=mesh_pixels(key)
    verts=(v[:,[0,2,1]]*.40).astype('f')
    f=verts[t]
    norm=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
    norm/=np.linalg.norm(norm,axis=1,keepdims=True).clip(min=1e-10)
    obj,_,_=template9(key)
    return verts,t,norm,c.astype('f'),ids,obj[0]
def parameters(key,params,size=192):
    verts,faces,norm,c,ids,pts=surfaces(key)
    mats=rotation(params)
    uv,z=project(pts,mats,.36)
    a,b=uv.amin(1),uv.amax(1)
    center=(a+b)/2
    zoom=params[:,5]*size/(b-a).amax(1)
    off=(params[:,3:5]+1)*size/2-center*zoom[:,None]
    for view,sc,shift in zip(mats.cpu().numpy(),zoom.cpu().numpy(),off.cpu().numpy()):
        local=verts@view
        depth=1./(1-local[:,2:])
        pos=local[:,:2]*depth*np.float32([1,-1])*sc/.36+shift
        xyz=np.concatenate([pos,depth],1)[faces]
        n=norm@view
        n[n[:,2]<0]*=-1.
        lum=n@np.float32([-.36,.49,.71])
        attr=np.stack([ids,(155+94*lum).clip(68,248),(225*lum.clip(min=0)**16).clip(0,240)],1).astype('uint8')
        yield xyz,attr
def layers9(key,params,size=192):
    return np.stack([raster9(x,c,size) for x,c in parameters(key,params,size)])
def validate9():
    # For EVERY front part in the chosen scenes, compare the second layer with a true re-render minus that part.
    matched=sites=shots=0
    for ix in (0,9,26,44):
        key=families('train')[ix];poses=load_reg(f'parts-train-{ix:02}')['p'][:2,0]
        for xyz,attr in parameters(key,poses,96):
            both=raster9(xyz,attr,96)
            front=gen.depth.render(96,xyz[:,:,:2],xyz[:,:,2],attr,0)
            assert np.array_equal(front,both[:,:,:3])
            for i in np.unique(front[:,:,0]):
                if not i:continue
                visible=front[:,:,0]==i
                others=attr[:,0]!=i
                missing=gen.depth.render(96,xyz[others,:,:2],xyz[others,:,2],attr[others],0)
                assert np.array_equal(both[visible,3:],missing[visible])
                assert np.array_equal(front[~visible],missing[~visible])
                matched+=1;sites+=int(visible.sum())
            shots+=1
    return dict(views=shots,removed_render_agreement=matched,front_pixels=sites)
def build_train():
    assert not (L9/'locked.json').exists()
    proof=validate9();print(proof,flush=True)
    if not (L9/'check.json').exists():save09(L9/'check.json',proof)
    for s in ['dev','train']:
        files=[]
        for j,key in enumerate(families(s)):
            name=f'parts-{s}-{j:02}'
            path=L9/f'{name}.npz'
            if not path.exists():
                pose=load_reg(name)['p'][:,0]
                z=layers9(key,pose)
                assert not ((z[:,:, :,0]>0)&(z[:,:,:,0]==z[:,:,:,3])).any()
                with path.open('xb') as f:np.savez_compressed(f,z=z)
            files.append([path.name,sha09(path)])
            if j%10==0:print(s,j,flush=True)
        ledger=L9/f'{s}-layers.json'
        if not ledger.exists():save09(ledger,dict(files=files,source=sha09(A/'peel09.py')))
if __name__=='__main__':build_train()
