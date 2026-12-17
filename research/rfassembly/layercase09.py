"""Reusable component inference and a predeclared independent camera/shape audit for indexed geometry."""
from under09 import *
from decision09 import component9,serialize9,pack_prediction
from align09 import observe,load9
from register09 import VisibleViews,visible_fit,load_oc,screen
from field09 import observable9
from parts09 import pools,surface,card,from_source
from clutterdata09 import mobile
from variants09 import independent,intervention
def keys9():
    unavailable={r['hash'] for s in ('train','dev') for r in pools[s]}
    first=families('test')
    for pattern in first[4:]:
        unavailable.add(pools['test'][int(pattern.split('_')[2])]['hash'])
    out=[]
    for i,r in enumerate(pools['test']):
        if r['hash'] in unavailable:continue
        size=min(len(r['bricks']),16+len(out)*3)
        if size<3:continue
        # Exclude equal structure prefixes from the other splits, regardless of overall file identity.
        if any(a['bricks'][:size]==r['bricks'][:size] for k in ('train','dev') for a in pools[k]):continue
        out.append(f'shape_test_{i}_{size}_{int(len(out)%4==0)}_{90536+i}')
        unavailable.add(r['hash'])
        if len(out)==6:break
    assert len(out)==6 and set(out).isdisjoint(first)
    return first[:4]+out
def lock_layers():
    sealed9()
    assert not (L9/'locked.json').exists()
    r=read09(L9/'under.json')['selected']
    files=['under.json','check.json','train-layers.json','dev-layers.json','compiler.json',*r['files']]
    state=dict(keys=keys9(),seed=695113,original=sha09(D9/'sealed.json'),files={k:sha09(L9/k) for k in files},
        code={k:sha09(A/k) for k in ['layers09.json','Peel09.cs','peel09.py','under09.py','layercase09.py','clutterdata09.py']},
        source='20 independently simulated cameras per mesh. Half with held-out photographic background crops. 5 matched variants per pair. Same ID lighting geometry. No camera or footprint metadata passed to the predictor. No test parameter selection.',
        scoring='Compare image flags, exact slot alerts, top candidates, location and false alerts for every pair. Ignore <5% visible in independent intervention only when computing positives. Report hidden cases separately.')
    save09(L9/'locked.json',state)
    print('layer lock',sha09(L9/'locked.json'),flush=True)
@lru_cache(1)
def frozen_layer():
    state=read09(L9/'locked.json')
    assert state['original']==sha09(D9/'sealed.json')
    for k,h in state['files'].items():assert sha09(L9/k)==h
    for k,h in state['code'].items():assert sha09(A/k)==h
    return state
@lru_cache(1)
def chosen_layer():
    frozen_layer()
    q=read09(L9/'under.json')['selected']
    return load_under(q['files']),q['threshold']
def trials9(index):
    cfg=frozen_layer()
    key=cfg['keys'][index]
    mesh=mesh_pixels(key);palette=mesh[2]
    rng=np.random.default_rng(cfg['seed']+index*91)
    labels=from_source(key)[0]
    backgrounds=mobile('calibration')[1]
    ims=[];info=[]
    for view in range(20):
        aa,bb,target,q=surface(mesh,rng)
        m=aa[:,:,0]==target
        assert (aa[:,:,0]!=bb[:,:,0]).sum()==m.sum()
        below=float((bb[:,:,0][m]>0).mean())
        if view%2:
            bg=cv2.resize(backgrounds[(view*3+index)%len(backgrounds)].astype('f'),(384,384),interpolation=3)
        else:
            bg=rng.uniform(75,208,(1,1,3))+cv2.resize(rng.normal(0,13,(5,5,3)),(384,384))
        noise=rng.normal(0,rng.uniform(1.,4.),(384,384,3)).astype('f')
        light=rng.uniform(.79,1.20,3).astype('f')
        normal=card(aa,palette,noise,bg,light)
        removed=card(bb,palette,noise,bg,light)
        for j,mode in enumerate(['clear','partial','crop','hidden','random']):
            seed=cfg['seed']+index*2500+view*8+j
            if mode=='random':
                rgb,g,oc,p=independent([normal,removed],m,'crop' if (view+index)%2 else 'partial',seed)
            else:
                rgb,g,oc,p=intervention([normal,removed],m,mode,seed)
            for y in (0,1):
                ims.append(rgb[y])
                info.append(dict(mode=mode,label=y,slot=target,design=str(labels[target-1][2]),key=key,scene=view,
                     fraction=p,backed_fraction=below,ground=g*y))
    return key,ims,info
@torch.no_grad()
def layer_inference(key,x,obs,cover,p):
    models,cut=chosen_layer()
    z=heat9(heads9(),x)[:,0]
    rendered=layers9(key,p[:,0])
    d=under_fields(key,x,obs,cover,rendered,z)
    pred=owner_scores(models,d)
    values,idx=pred.topk(min(3,pred.shape[1]),dim=1)
    ix=F.pad((idx+1)*(values>-19.),(0,3-values.shape[1]))
    atlas=F.avg_pool2d(((d['ids']==ix[:,0,None,None])&(d['ids']>0)).float()[:,None],2)[:,0]
    h=z+1.7*d['gain']+1.7*torch.log((atlas*(1-x[:,48].float())).clamp_min(.0001))
    flag,fit,area=observable_flags(x)
    order=ix.cpu().numpy()
    return pack_prediction(h,values[:,0].cpu().numpy(),cut,flag,fit,area,order[:,0],order[:,1],order)
@torch.no_grad()
def analyze_assembly(net,head,veil,key,images):
    obs=observe(net,head,images)
    cover=screen(veil,obs)
    shape=VisibleViews(key)
    layer,p,v,idx=visible_fit(shape,obs,cover)
    o=obs.half().float();c=cover.half().float()
    l=layer.half().float()
    x=torch.cat([observable9(net,*args) for args in zip(*(a.split(24) for a in [o,l,v,c]))]).half()
    return x,o,c,l,p,idx
def run_layer_cases():
    frozen_layer();torch.set_num_threads(2);cv2.setNumThreads(1)
    net,head=load9();veil=load_oc()
    for j in range(10):
        dest=L9/f'response-{j:02}.json'
        if dest.exists():continue
        key,photos,truth=trials9(j)
        x,o,c,l,p,idx=analyze_assembly(net,head,veil,key,photos)
        base=component9(x,idx.cpu().numpy())
        newer=layer_inference(key,x,o,c,p)
        ret=dict(base=serialize9(base),layers=serialize9(newer),digest=hashlib.sha256(b''.join(q.tobytes() for q in photos)).hexdigest())
        archive=L9/f'vis-{j:02}.npz'
        if not archive.exists():
            with archive.open('xb') as f:np.savez(f,obs=o.half().cpu().numpy(),cover=c.half().cpu().numpy(),layer=l[:,0].half().cpu().numpy(),pose=p.cpu().numpy())
        save09(dest,ret)
        print('scored',j,len(photos),flush=True)
if __name__=='__main__':
    if not (L9/'locked.json').exists():lock_layers()
    run_layer_cases()
