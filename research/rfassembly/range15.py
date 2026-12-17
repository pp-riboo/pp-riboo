"""Debias range along a sightline using the training cameras only. The camera sensor is never an input at test time."""
from lensdev15 import *
RANGE15=S15/'range'
REG15=RANGE15/'from-train.json'
CHOICE15=RANGE15/'choice.json'
METHOD_RANGE15=('mean_init','ray_fit')
def area_feat15(r):
    m=r['map'].astype('u1')
    areas=np.maximum(m.sum((1,2)),30)
    outer=np.array([np.sum(z-cv2.erode(z,np.ones((3,3),'u1')))for z in m])
    return np.stack([np.ones(len(m)),(outer/areas).clip(0,.40)],1)
def ranged15(x,k,poses,fg,tag):
    method,mode=tag.split(':')
    r=solve15(x,k,poses,fg,method)
    if mode=='as_is':return r
    weights=read09(REG15)['fit'][method][mode]
    factor=np.exp(area_feat15(r)@np.float64(weights)).clip(.86,1.12)
    r['t']=r['t']*factor[:,None]
    r['map']=np.stack([draw15(project15(x,m,t,k)[0])for m,t in zip(r['rot'],r['t'])])
    return r
def fit_range15(x,y):
    # Robust regression in log depth. Perimeter fraction should explain raster splat dilation.
    out={'median':[float(np.median(y)),0.]}
    b=np.array(out['median'])
    for _ in range(20):
        w=(1+((y-x@b)/.031)**2)**-.5
        b=np.linalg.solve((x.T*w)@x+np.diag([.0004,.09]),x.T@(w*y))
    out['boundary']=b.tolist()
    return out
def tag15():
    return dict(modules={k:sha09(A/k)for k in ('range15.py','lens15.py','lensdev15.py','freepose15.py')},
          source=sha09(LENDEV15),learning=sha09(FEAT15/'train.json'),scope='One parametric correction for all products. Fit on all 594 training cameras. Models see RGB and CAD only. No test camera input.')
@torch.no_grad()
def train_range15():
    assert not LOCK15.exists()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(RANGE15/'origin.json',tag15())
    d,meta=join15('train');use=meta['condition']=='photo'
    groups=meta['group'][use]
    positions=torch.as_tensor(np.flatnonzero(use),device='cuda')
    d['index']=d['index'][positions];d['request']=d['request'][positions]
    del d['mask']
    filt=predict15(asset15('target'),d)
    out={k:[]for k in METHOD_RANGE15};oc=load_oc()
    tick=perf_counter()
    for i,n in enumerate(verified15()['development']['train']):
        file=RANGE15/(n+'.npz')
        if not file.exists():
            item=load_scene15('train',i)
            pictures=item['images'][item['source'][item['kind']=='photo']]
            mesh=mesh15('train',i);x=footprint15(mesh)
            model=Free15(Neutral15(mesh))
            fg=filt[groups==i]
            obs=radio15(fg,pictures);occl=screen(oc,obs)
            guess=record_pose15(model,obs,occl)['pose']
            fg=fg.cpu().numpy()
            values={tag:solve15(x,K15(),guess,fg,tag)for tag in METHOD_RANGE15}
            # Supervised range target is only accessed after computing the pose.
            center,diameter=world15(scan(n)[0])
            E=np.stack([pose_for_grading(n,s)[0]for s in frame_names(n)])
            depth=np.einsum('ij,ij->i',center[None]-E[:,:3,3],E[:,:3,2])/diameter
            assert len(depth)==len(guess)
            pack={tag:np.c_[area_feat15(r),np.log(depth/r['t'][:,2])]for tag,r in values.items()}
            with file.open('xb')as f:np.savez(f,**pack)
        with np.load(file,allow_pickle=False)as rec:
            for tag in METHOD_RANGE15:out[tag].append(rec[tag])
        if i==0 or i%4==3:print('train range',i+1,round(perf_counter()-tick,1),flush=True)
    fits={}
    for tag,v in out.items():
        a=np.concatenate(v)
        assert len(a)==594 and np.isfinite(a).all()
        fits[tag]=fit_range15(a[:,:2],a[:,2])
    frozen_file(REG15,dict(plan=tag15(),fit=fits,source=[sha09(RANGE15/(n+'.npz'))for n in verified15()['development']['train']]))
    print(fits,flush=True)
def devrange15():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    assert not LOCK15.exists()
    assert read09(REG15)['plan']==tag15()
    d,meta=join15('dev');obs,groups=state_maps15(d,meta)
    scores={}
    for i,n in enumerate(verified15()['development']['dev']):
        x=footprint15(mesh15('dev',i));world=world15(scan(n)[0])
        camera=[pose_for_grading(n,s)for s in frame_names(n)]
        truth=d['mask'][torch.as_tensor((meta['condition']=='photo')&(meta['group']==i),device='cuda')].cpu().numpy()>=128
        path=S15/'pose_dev'/(n+'.npz')
        assert sha09(path)==read09(S15/'pose_dev/scores.json')['sources'][i]
        with np.load(path)as ar:ps=ar['target_free__pose']
        fg=obs['target'][groups==i].cpu().numpy()
        for m in METHOD_RANGE15:
            for mode in ('as_is','median','boundary'):
                k=m+':'+mode
                rec=ranged15(x,K15(),ps,fg,k)
                values=observed15(x,world,camera,truth,rec)
                scores.setdefault(k,[]).append(values)
    evals={k:scorecam15(unite15(r))for k,r in scores.items()}
    chosen=max(evals,key=lambda s:evals[s]['utility'])
    frozen_file(CHOICE15,dict(source=sha09(REG15),dev=evals,chosen=chosen,
           scope='Pick one common rule using the developer utility in scorecam15, including add, pixel and angle terms. No labels of evaluation photos.'))
    for k,r in evals.items():print(k,*[round(r[y],4)for y in ('iou','deg','both','px','px8','add10','hard','utility')])
    print(chosen)
if __name__=='__main__':
    train_range15();devrange15()
