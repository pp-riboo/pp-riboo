"""Camera proposals for a specified 3D reference. RGB alone is used to find and align the reference; family IDs only group files."""
from optimize29 import *
from predict27 import indices27,rgb27
OBS29=S29/'observed'
COARSE29=S29/'rough'
FROZEN29=S29/'sealed.json'
def save29(f,table):
    assert f.resolve()==f and f.is_relative_to(S29)
    f.parent.mkdir(exist_ok=True,parents=True)
    for k,v in table.items():
        assert v.dtype.kind in ('f','u','b','i')and np.isfinite(v).all(),k
    if not f.exists():
        with f.open('xb')as stream:np.savez_compressed(stream,**table)
    with np.load(f,allow_pickle=False)as d:
        assert set(d.files)==set(table) and all(np.array_equal(d[k],v)for k,v in table.items())
    return sha09(f)
def load29(f,digest):
    assert f.resolve()==f and f.is_relative_to(S29)and sha09(f)==digest
    with np.load(f,allow_pickle=False) as d:return dict(d)
def roots29(z):
    assert z in ('dev','audit')
    return manifest24()['names'][z]
def square_camera29(z,n):
    assert n in roots29(z)
    return [rgb27(z,(n,t))for t in roots29(z)[n]]
def sceneobs29(z):
    return dict(frame=sha09(INPUT24),surface=sha09(RESULT28),recheck=sha09(LEARN28/'reload.json'),
          role=z,code=codes24('dense28 observe28 fit28 pilot29'),definition='One public RGB frame, no crop, no sensor metadata or silhouettes. Fixed horizontal flip test time average. The second pass sees only the estimate of the first pass.')
def checklock29(z):
    if z=='audit':
        seal=read09(FROZEN29)
        assert seal['observation']==sceneobs29(z)and seal['visual']==rules29(z)
    else:assert z=='dev'
def create_obs29(z):
    checklock29(z)
    seed25(SEED28)
    cfg=OBS29/z/'settings.json'
    frozen_file(cfg,sceneobs29(z))
    m=latest28();start=perf_counter();groups={}
    for i,n in enumerate(roots29(z)):
        path=OBS29/z/(n+'.npz');note=path.with_suffix('.json')
        if not note.exists():
            frames=square_camera29(z,n)
            digest=[hashlib.sha256(f.tobytes()).hexdigest()for f in frames]
            result=many28(m,frames)
            signature=save29(path,result)
            frozen_file(note,dict(sources=sha09(cfg),photo=digest,hash=signature,views=len(frames)))
        assert read09(note)['sources']==sha09(cfg)and read09(note)['hash']==sha09(path)
        groups[n]=sha09(note)
        print('RGB fields',z,i+1,len(groups),int(perf_counter()-start),'s',flush=True)
    frozen_file(OBS29/(z+'.json'),dict(settings=sha09(cfg),groups=groups))
def reading29(x):
    return NS(combined=f29(x['combined']),box=f29(x['box']),detail=f29(x['detail']),
              zoom=f29(x['zoom']),center=f29(x['focus']),base=f29(x['base']))
def observation29(z,n):
    checklock29(z)
    f=OBS29/z/(n+'.json');p=read09(OBS29/(z+'.json'))
    assert p['groups'][n]==sha09(f)
    q=read09(f)
    assert p['settings']==q['sources']==sha09(OBS29/z/'settings.json')
    assert read09(OBS29/z/'settings.json')==sceneobs29(z)
    return load29(f.with_suffix('.npz'),q['hash'])
def rules29(z):
    return dict(camera=BASIS29,coarse=ROUGH29,local=LOCAL29,split=z,code=codes24('coarse29 optimize29 geometry29 pilot29 observe28'),
           study='Geometry only on camera subjects. No reference color, label mask, pose, presumed upright pose, source ID feature or private photo enters the solver. Each frame evaluated independently. Pose search uses computed fields, no photo intrinsics or camera truth. Calibration used for grading only.')
@torch.inference_mode()
def guess29(g,obs,focal=FOCAL29):
    data=reading29(obs)
    obj=samples29(g)
    bank=coarse_grid29(obj)
    broad=coarse29(bank,data.combined,data.box,focal)
    local=advance29(obj,data,broad,focal)
    p=tensors29(local)
    p.update({'wide_'+name:v for name,v in tensors29(broad).items()})
    assert np.allclose(np.linalg.det(p['rot']),1.,atol=.00001)
    assert np.min(p['t'][:,:,2])>.49
    return p
def initial29(z):
    checklock29(z)
    seed25(SEED29)
    cfg=COARSE29/z/'settings.json'
    frozen_file(cfg,rules29(z))
    start=perf_counter();groups={}
    for i,n in enumerate(roots29(z)):
        path=COARSE29/z/(n+'.npz');meta=path.with_suffix('.json')
        content=observation29(z,n)
        if not meta.exists():
            g=world29(n)
            output=guess29(g,content)
            h=save29(path,output)
            frozen_file(meta,dict(weights=sha09(cfg),file=h,source=sha09(OBS29/z/(n+'.json')),geometry=sha09(SEQ[n]/'mesh/gt_mesh.ply')))
        groups[n]=sha09(meta)
        record=read09(meta)
        assert record['weights']==sha09(cfg)and record['file']==sha09(path)and record['source']==sha09(OBS29/z/(n+'.json'))
        print('visual poses',z,i+1,len(content['box']),int(perf_counter()-start),'s',flush=True)
    frozen_file(COARSE29/(z+'.json'),dict(sources=sha09(OBS29/(z+'.json')),settings=sha09(cfg),groups=groups))
def initial_read29(z,n):
    checklock29(z)
    cfg=read09(COARSE29/(z+'.json'))
    f=COARSE29/z/(n+'.json')
    assert cfg['groups'][n]==sha09(f)and cfg['sources']==sha09(OBS29/(z+'.json'))
    assert read09(f)['weights']==cfg['settings']==sha09(COARSE29/z/'settings.json')
    assert read09(COARSE29/z/'settings.json')==rules29(z)
    return load29(f.with_suffix('.npz'),read09(f)['file'])
if __name__=='__main__':
    for a in sys.argv[1:]:
        z,op=a.split(':')
        if op=='read':create_obs29(z)
        elif op=='solve':initial29(z)
        else:raise ValueError('invalid pose request')
