"""Counterfactual at every visible location. Depth peel excludes the entire part, not just the nearest triangle."""
from fitted35 import *
from draw32 import camera32,MODE32,cook23
import atexit,os,struct,subprocess
PEEL35=S35/'peeling'
PEELTEST35=PEEL35/'verified.json'
CODE35=A/'Peel35.cs'
EXE35=PEEL35/'Peel35.exe'
BUILD35=PEEL35/'build.json'
proc35=None
def stop35():
    global proc35
    if proc35 is not None:
        proc35.stdin.close();proc35.wait(timeout=12);proc35=None
atexit.register(stop35)
def compile35():
    assert CODE35.resolve()==CODE35 and EXE35.resolve()==EXE35 and EXE35.is_relative_to(S35)
    PEEL35.mkdir(parents=True,exist_ok=True)
    if not EXE35.exists():
        assert not BUILD35.is_file()
        csc=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
        env=dict(os.environ,TEMP=str(PEEL35),TMP=str(PEEL35))
        subprocess.run([str(csc),'/nologo','/optimize+','/out:'+str(EXE35),str(CODE35)],env=env,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        frozen_file(BUILD35,dict(source=sha09(CODE35),executable=sha09(EXE35)))
    assert read09(BUILD35)==dict(source=sha09(CODE35),executable=sha09(EXE35))
def triangles35(xyz,owner,size):
    global proc35
    assert 4<=size<=1024 and xyz.shape==(len(owner),3,3)and 1<=len(owner)<=750000
    assert np.isfinite(xyz).all()and owner.min()>0 and xyz[:,:,2].min()>0
    if proc35 is None:
        compile35()
        proc35=subprocess.Popen([str(EXE35)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    h=proc35
    h.stdin.write(struct.pack('<ii',size,len(owner)))
    h.stdin.write(np.ascontiguousarray(xyz,dtype='<f4').tobytes())
    h.stdin.write(np.ascontiguousarray(owner,dtype='<i4').tobytes())
    h.stdin.flush()
    b=h.stdout.read(8*size**2)
    if len(b)!=8*size**2:raise IOError('Incomplete paired rendering')
    return np.frombuffer(b,'<i4').reshape(2,size,size)-1
def layers35(g,r,t,focal,size=384,principal=None):
    p=g.x@np.float32(r)+np.float32(t)
    z=p[:,2]
    assert z.min()>.006 and g.owner is not None
    pp=np.float32(principal if principal is not None else [size/2]*2)
    uv=p[:,:2]*((focal*size*.5)/z[:,None])+pp
    xyz=np.column_stack([uv,1./z])[g.t]
    pair=triangles35(xyz,g.owner,size)
    ids=np.where(pair>=0,g.owner[pair],0)
    assert not ((ids[1]!=0)&(ids[1]==ids[0])).any()
    assert not ((ids[1]!=0)&(ids[0]==0)).any()
    return NS(ids=ids,face=pair,xyz=p,pp=pp,fx=focal*size*.5)
def sample35(g,m,r,t,ix,y,x):
    face=m.face[ix,y,x];mask=face>=0
    ids=m.ids[ix,y,x]
    v=m.xyz[g.t[face,0]]
    c=g.norm[face]@np.float32(r)
    ray=np.stack([x+.5,y+.5],-1).astype('f')
    ray=(ray-m.pp)/m.fx
    den=(c[...,:2]*ray).sum(-1)+c[...,2]
    depth=np.where(mask&(abs(den)>1.e-6),(v*c).sum(-1)/np.where(abs(den)>1.e-6,den,1.),v[...,2])
    normal=np.where((c[...,2:]>0),-c,c);normal[...,2]*=-1.
    paint=g.color[face]if g.color is not None else np.zeros_like(normal)
    z=((depth-t[2])*248.+128.)[...,None]
    data=np.concatenate([127.5+126.5*normal,paint,z],axis=-1)
    return np.where(mask[...,None],np.uint8(np.rint(data.clip(0,255))),0)
def full35(rows):
    raw=cook23(rows)
    g=from_cad29(raw);g.palette=raw.rgb;g.count=len(rows)
    g.design=[None]+[a['design']for a in rows]
    return g
def trials35():
    from assembly23 import stage23
    cv2.setNumThreads(1);torch.set_num_threads(2)
    compile35()
    rng=np.random.default_rng(351119)
    logs=[]
    # A non-contiguous identifier >255, multiple faces belonging to the same physical part.
    tri=np.float32([[[0,0,z],[15,0,z],[0,15,z]]for z in [.1,.65,.55,.6,.22,.31,.21]])
    a=np.int32([7,300,400,300,5,678,1])
    for j in range(12):
        order=rng.permutation(len(a))
        pick=triangles35(tri[order],a[order],16)[:,1,1]
        assert list(a[order][pick])==[300,400]
    for i in range(16):
        g=assembly32(reserve25()['dev'][i])if i<12 else full35(stage23(['truck-11','truck-40','truck-63','helicopter-33'][i-12]))
        r,t,f=camera32(g,rng,MODE32[i%8])
        pix=layers35(g,r,t,f)
        m=pix.ids
        n=reference30(g);cfg=NS(pp=pix.pp,fx=pix.fx,side=384)
        top=projection30(n,cfg,r,t)
        conflict=int(np.count_nonzero(top.ids!=m[0]))
        for part in rng.permutation(np.unique(m[0][m[0]>0]))[:7]:
            if g.count<2:continue
            b=projection30(n,cfg,r,t,[part])
            supported=m[0]==part
            true=b.ids[supported];lower=m[1][supported]
            err=int(np.count_nonzero(true!=lower))
            y,x=np.where(supported)
            raw=sample35(g,pix,r,t,1,y,x)
            assert raw.shape==(len(x),7)and not raw[lower==0].any()
            logs.append(dict(visible=len(x),behind=int((lower>0).sum()),surface=err,mismatch=conflict,pieces=g.count))
    assert len(logs)>48 and max(x['pieces']for x in logs)==270
    totals={k:sum(x[k]for x in logs)for k in ['visible','behind','surface']}
    print('views',16,'deletions',len(logs),totals,'max owner disagreement first',max(x['mismatch']for x in logs),flush=True)
    assert totals['surface']<.002*totals['visible']and max(x['mismatch']for x in logs)<95
    frozen_file(PEELTEST35,dict(code=codes24('peeling35 geometry29 ribbon30'),compiler=sha09(BUILD35),observations=logs,
            total=totals,definition='Compare second visible instance against explicit one-part deletion rendered by original depth worker. 16 projections and twelve analytically controlled order swaps.'))
if __name__=='__main__':trials35()
