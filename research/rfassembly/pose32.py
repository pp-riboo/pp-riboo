"""Estimate pose for images with unknown focal length. One photograph at a time with the intact reference only."""
from draw32 import S32,assembly32,save30,load30
from target31 import *
from madpack11 import packet11,LAB,animal,geometry11
from real12 import FAMILIES12,public12,CAD12,ref12,original12,BOUND12
REAL32=S32/'physical'
POSE32=REAL32/'protocol.json'
SPLITS32={'train':['Bird'],'dev':['Unicorn'],'history':FAMILIES12}
CAM32=dict(base=2.40,lens=[1.49,2.95,6.80],cycle=8,choices=4,color_weight=.26,
       reliability='A surface match is a hypothesis. Never use a slot unobserved by the camera to certify the assembly.',
       selection='Coarse initialization in full rotation space. Try several focal lengths for each rotation with iterative contour refinement. Optional agreement with nominal surface color. No calibrated camera input or measured pose.')
def settings32():
    return dict(targets={k:list(v)for k,v in SPLITS32.items()},configuration=CAM32,weight=sha09(RESULT28),body=sha09(FIXED30),
        study=sha09(FROZEN29),source=[sha09(p)for p in [LAB/'photos.json',CAD12/'presplit.json',BOUND12]],
        route=codes24('draw32 pose32 observe28 geometry29 coarse29 optimize29 pilot29 ribbon30 fitline30 predict30 grade30 madpack11 real12 pixref12'),
        previous='Reuse the historic assemblies. Bird is training, Unicorn development, Pig and Elephant recomparison only. The other four meshes are for comparison only, including pure omissions that are repeated views. No updates based on historic outcomes.')
def geom32(n):
    if n in FAMILIES12[:4]:
        ix=int(n[-1]);v,t,d=original12(ix)
        q=ref12()[str(ix)]
        assert q['source']==d
        slot=np.zeros(len(t),'i')
        for x in q['placements']:
            slot[x['start']:x['end']]=x['slot']
        assert 0<slot.min()and slot.max()==len(q['placements'])
        g=normalized29(v,t,slot)
        g.count=int(slot.max());g.design=[None]+[r['design']for r in q['placements']]
        g.palette=np.full((g.count+1,3),154.,'f');g.palette[0]=0.
        return g
    assert n in LABNAMES32()
    return assembly32(dict(part=animal(n)))
def LABNAMES32():return ('Pig','Elephant','Bird','Unicorn')
def real_frames32(n):
    if n in LABNAMES32():rgb=packet11(n)
    else:
        _,_,rgb,known=public12(n)
        assert not known
    assert rgb.ndim==4 and rgb.shape[1:]==(384,384,3)and rgb.dtype==np.uint8
    return list(rgb)
def chroma32(p):
    y=p.mean(2,keepdims=True)
    return np.concatenate([(p-y)/(.26+y),y*.85],2)
def color32(g,im,q):
    if g.color is None or not im.mask.any():return 0.
    pix=im.mask&(q.visible>.32)&(q.cover<.45)
    if int(pix.sum())<20:return 0.
    intended=g.palette[im.ids]/255.
    a=chroma32(intended)[pix];b=chroma32(q.rgb)[pix]
    # Robust per-image lighting bias. Winsorize errors to avoid letting a genuinely missing part drive camera selection.
    shift=np.median(a-b,0,keepdims=True).clip(-.23,.23)
    dist=np.linalg.norm(a-b-shift*.82,axis=1)
    contrast=(a-np.mean(a,axis=0))*(b-np.mean(b,axis=0))
    dot=float(contrast.mean()/max(float(np.std(a-a.mean(0))*np.std(b-b.mean(0))),.002))
    return .67*float(np.mean(np.exp(-dist*3.3)))+.33*np.clip(dot,-1.,1.)
def multilens32(g,images,obs,initial,cfg=CAM32):
    model=reference30(g)
    results=[]
    for j,image in enumerate(images):
        pack=[]
        for focal in cfg['lens']:
            conf=dict(FINE30,focus=focal,cycles=cfg['cycle'],candidates=cfg['choices'])
            q=window30(image,obs,j,conf)
            t=initial['t'][j].copy()
            t[:,2]=(t[:,2]*focal/cfg['base']).clip(.58,42.)
            poses=refine30(model,q,initial['rot'][j],t,conf)
            for i,(rot,v,fit) in enumerate(zip(poses['rot'],poses['t'],poses['signals'],strict=True)):
                local=initial['score'][j,i]
                color=color32(g,projection30(model,q,rot,v),q)if g.color is not None else 0.
                score=fit[0]+.40*local+cfg['color_weight']*color
                pack.append(dict(rot=rot,t=v,signals=fit,quality=float(score),focal=focal,initial=float(local),color=float(color),rank=i))
        pack.sort(key=lambda x:-x['quality'])
        assert np.isfinite(pack[0]['quality'])
        results.append({k:np.stack([p[k]for p in pack])for k in pack[0]})
    merged={k:np.stack([d[k]for d in results])for k in results[0]}
    assert np.allclose(np.linalg.det(merged['rot']),1.,atol=.0001)
    return merged
def conditions32():
    assert read09(POSE32)==settings32()
def store32(n,g,frames,model):
    folder=REAL32/n
    digest=hashlib.sha256(np.stack(frames).tobytes()).hexdigest()
    p=REAL32/(n+'.json')
    if not p.is_file():
        fin={};begin=perf_counter()
        for j in range(0,len(frames),16):
            batch=frames[j:j+16];file=folder/('%04d.npz'%j)
            if not file.with_suffix('.json').exists():
                obs=many28(model,batch)
                initial=guess29(g,obs,CAM32['base'])
                best=multilens32(g,batch,obs,initial)
                saved=save30(file,dict(**obs,**best),S32)
                frozen_file(file.with_suffix('.json'),dict(protocol=sha09(POSE32),rgb=digest,block=j,sha=saved))
            link=read09(file.with_suffix('.json'))
            assert link['protocol']==sha09(POSE32)and link['rgb']==digest and link['sha']==sha09(file)
            fin[file.name]=link['sha']
            if j%48==0 or j+16>=len(frames):print(n,j+len(batch),'of',len(frames),int(perf_counter()-begin),'seconds',flush=True)
        frozen_file(p,dict(files=fin,protocol=sha09(POSE32),input=digest,views=len(frames),color=g.color is not None,sites=g.count))
    a=read09(p)
    assert a['protocol']==sha09(POSE32)and a['input']==digest
    return sha09(p)
def series32(z):
    assert z in SPLITS32
    seed25(SEED29);torch.set_num_threads(2);cv2.setNumThreads(1)
    frozen_file(POSE32,settings32())
    model=latest28();subjects={}
    for n in SPLITS32[z]:
        g=geom32(n);frames=real_frames32(n)
        subjects[n]=store32(n,g,frames,model)
    frozen_file(REAL32/(z+'.json'),dict(profiles=sha09(POSE32),subjects=subjects))
def real_read32(z,n,fields=None):
    assert n in SPLITS32[z]
    rec=read09(REAL32/(z+'.json'))
    f=REAL32/(n+'.json')
    assert rec['profiles']==sha09(POSE32)and rec['subjects'][n]==sha09(f)
    hdr=read09(f)
    out=defaultdict(list)
    for file,h in sorted(hdr['files'].items()):
        p=REAL32/n/file
        assert sha09(p)==h
        with np.load(p,allow_pickle=False)as block:
            for k in fields if fields else block.files:out[k].append(block[k])
    return {k:np.concatenate(v)for k,v in out.items()}
if __name__=='__main__':
    for z in sys.argv[1:]:series32(z)
