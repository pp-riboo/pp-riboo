"""Z-buffered procedural images. No controlled or uncontrolled target photograph is needed for onboarding."""
from shelf20 import *
import sys,cv2,os,importlib.util,math,time
from functools import lru_cache
TURN20=S20/'studio'
NREF20=96
NFIT20=80
WORKER20=BODY19/'DepthRaster.exe'
@lru_cache(1)
def raster20():
    py=BODY19.parent/'depth.py';cs=BODY19.parent/'DepthRaster.cs'
    assert sha09(py)=='ba1a559daac0835bc7e32ad9306f64972f85122c08bf1616d2ddfc2428e03353'
    assert sha09(cs)=='b0dd59b875d5beaf624d2988d7d19f971ccc05cea0e55c616fc64b7da60e7c3d'
    assert sha09(WORKER20)=='dca63fe8b27d6568ed6b675e2cc367a4f4e680358f96745708b0c946256dfbb9'
    spec=importlib.util.spec_from_file_location('project_depth',py);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    mod.check()
    return mod
def screen20(rng,j,train):
    if train:
        b=rng.uniform(-1,1);lon=rng.uniform(-np.pi,np.pi)
        eye=np.array([np.sqrt(1-b*b)*np.cos(lon),np.sqrt(1-b*b)*np.sin(lon),b])
        if j%3==0:
            eye=rng.normal(0,.20,3);eye[(j//3)%3]+=rng.choice([-1,1])
        spin=rng.uniform(-np.pi,np.pi)
    else:
        if j<48:
            index=j//8;axis=index%3
            eye=np.zeros(3);eye[axis]=1 if index<3 else -1
            u=(j%8)*2.399963
            radius=[0.,.11,.16,.23,.29,.37,.46,.61][j%8]
            eye[(axis+1)%3]=np.sin(u)*radius
            eye[(axis+2)%3]=np.cos(u)*radius
            spin=(j%4)*np.pi/4.+rng.uniform(-.06,.06)
        else:
            b=((j-48)+.5)*2/(NREF20-48)-1.;lon=(j-48)*2.399963
            eye=np.array([np.sqrt(1-b*b)*np.cos(lon),np.sqrt(1-b*b)*np.sin(lon),b])
            spin=(j%8)*np.pi/4.+rng.uniform(-.25,.25)
    eye/=np.linalg.norm(eye)
    a=np.eye(3)[np.argmin(np.abs(eye))]
    x=np.cross(a,eye);x/=np.linalg.norm(x)
    y=np.cross(eye,x)
    use=np.array([x*np.cos(spin)+y*np.sin(spin),-x*np.sin(spin)+y*np.cos(spin),eye])
    assert abs(np.linalg.det(use)-1.)<.00001
    return use.astype('f')
def prep20(k):
    v,f=local(k+'.dat')
    # LDraw has downward y; put the studs along z in a right-handed coordinate system.
    v=v[:,[0,2,1]]*np.float32([1,1,-1])
    v-=.5*(v.max(0)+v.min(0))
    tri=v[f];d=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n=d/np.maximum(1e-6,np.linalg.norm(d,axis=1,keepdims=True))
    return v,f,n
def show20(source,rng,j,train):
    base,faces,norm=source
    rot=screen20(rng,j,train)
    v=base@rot.T
    bound=np.ptp(v,axis=0);diam=np.linalg.norm(bound)
    camera=diam*(rng.uniform(3.5,16)if train else 9.)
    xy=v[:,:2]/(1.-v[:,2:]/camera)
    xy[:,1]*=-1
    span=np.ptp(xy,0);size=320
    scale=(size*(rng.uniform(.67,.9)if train else .81))/span.max()
    p=(xy-.5*(xy.max(0)+xy.min(0)))*scale+size*.5
    if train:p+=rng.uniform(-size*.033,size*.033,2)
    w=norm@rot.T
    w=np.where(w[:,2:3]<0,-w,w)
    light=np.array([rng.uniform(-.85,.85),rng.uniform(.05,.95),rng.uniform(.60,.9)],'f')
    light/=np.linalg.norm(light)
    spec=light+np.float32([0,0,1]);spec/=np.linalg.norm(spec)
    face=(w@light).clip(0,1)
    shine=((w@spec).clip(0,1)**18)*rng.uniform(.07,.38)
    a=rng.uniform(.23,.51)
    tint=(rng.uniform(42,212)if train else [104.,192.,153.,68.][j%4])
    ink=np.clip(tint*(a+face*(1.-a)*1.08)+shine*210.+w[:,2]*6.,7.,248.)
    # Encode depth quantile and a per-face brightness in a single CPU rasterisation.
    depth01=(v[:,2]-v[:,2].min())/max(bound[2],1.e-4)
    z=depth01[faces].mean(1)
    painted=np.column_stack([ink,np.full(len(ink),253.),z*249.+1]).astype('u1')
    raw=raster20().render(size,p[faces],v[:,2][faces],painted,0)
    frame=cv2.resize(raw,(192,192),interpolation=cv2.INTER_AREA).astype('f')
    opacity=frame[:,:,1]/253.
    bg=rng.uniform(65.,243.)if train else 211.
    # A soft cast shadow and irregular highlights keep appearance separate from the part identity.
    dx,dy=rng.uniform(-4,5),rng.uniform(1,7)
    blur=float(rng.uniform(1.1,5))
    shadow=cv2.warpAffine(cv2.GaussianBlur(opacity,(0,0),blur),np.float32([[1,0,dx],[0,1,dy]]),(192,192))
    border=cv2.dilate(opacity,np.ones((3,3),'u1'))-opacity
    gr=frame[:,:,0]+(1-opacity)*(bg-shadow*min(55.,.33*bg)-border*12)
    if train:
        variation=cv2.resize(rng.normal(0,8.,(4,4)).astype('f'),(192,192),interpolation=cv2.INTER_CUBIC)
        gr+=variation+rng.normal(0,2.8,gr.shape).astype('f')
        if rng.random()<.43:gr=cv2.GaussianBlur(gr,(5,5),rng.uniform(.40,1.3))
    area=int(np.count_nonzero(opacity>.5))
    if area<10:raise ValueError('empty projection')
    return gr.clip(0.,255.).astype('u1'),(opacity>.5),np.float32([span[0],span[1],scale,area])
def cfg20():
    return dict(sets=sha09(SOURCES20),raster=sha09(WORKER20),program=sha09(A/'turntable20.py'),
        model=sha09(A/'omrshape10.py'),sizes=[NFIT20,NREF20],train='80 independently lit random views. 96 other CAD views for retrieval. Images are simulations only, not measured performance.')
def keys20(role):
    return roster20({'query':'train','gallery':'base','extension':'dev','more':'test','official':'independent'}[role])
def stamp20(role):
    before=TURN20/'stamp.json'
    if role=='gallery'and before.is_file():
        # Only this completed gallery predates fixing a Windows-reserved directory name.
        assert read09(before)==dict(cfg20(),program='aed462552b8e3da6ca15d958cdfad6ff3233e7c775ea23f2bc2d8400fbbede1a')
        return before
    return TURN20/'generator.json'
def turnfile20(role,k):
    assert k in keys20(role) and re.fullmatch('[0-9a-z]+',k)
    return TURN20/role/(k+'.npz')
def build20(role):
    keys=keys20(role)
    fit=role=='query'
    if role in ('more','official'):assert FREEZE20.exists()
    else:assert not FREEZE20.exists()
    n=NFIT20 if fit else NREF20
    tic=time.perf_counter();index={}
    stamp=stamp20(role)
    if stamp.name!='stamp.json':frozen_file(stamp,cfg20())
    for i,k in enumerate(keys):
        dest=turnfile20(role,k);dest.parent.mkdir(parents=True,exist_ok=True)
        mark=dest.with_suffix('.json')
        if not mark.exists():
            key=hashlib.sha256(f'{SEED20}-{role}-{k}'.encode()).hexdigest()
            rng=np.random.default_rng(int(key[:10],16));data=prep20(k)
            ims,masks,notes=map(np.stack,zip(*(show20(data,rng,j,fit)for j in range(n))))
            if not dest.exists():
                with dest.open('xb')as f:np.savez(f,gray=ims,shape=np.packbits(masks,2),sizing=notes)
            else:
                with np.load(dest,allow_pickle=False)as z:assert np.array_equal(z['gray'],ims)and np.array_equal(z['shape'],np.packbits(masks,2))
            frozen_file(mark,dict(role=role,part=k,hash=sha09(dest),n=len(ims)))
        assert read09(mark)==dict(role=role,part=k,hash=sha09(dest),n=n)
        index[k]=sha09(dest)
        if i%20==0:print('new CAD',role,i+1,len(keys),round(time.perf_counter()-tic,1),flush=True)
    frozen_file(TURN20/(role+'.json'),dict(config=sha09(stamp),hashes=index))
    print('rendered',role,n*len(keys),flush=True)
@lru_cache(6)
def checkturn20(role):
    stamp=stamp20(role)
    if stamp.name!='stamp.json':assert read09(stamp)==cfg20()
    d=read09(TURN20/(role+'.json'))
    assert d['config']==sha09(stamp)and set(d['hashes'])==set(keys20(role))
    return d['hashes']
def getturn20(role,k):
    dest=turnfile20(role,k)
    assert checkturn20(role)[k]==sha09(dest)
    with np.load(dest,allow_pickle=False)as z:
        assert len(z['gray'])==(NFIT20 if role=='query'else NREF20)
        return z['gray'],np.unpackbits(z['shape'],axis=2).astype(bool),z['sizing']
if __name__=='__main__':
    cv2.setNumThreads(1)
    for s in sys.argv[1:]:build20(s)
