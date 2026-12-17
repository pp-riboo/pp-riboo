"""RGB-only smartphone inference and precommitted stress conditions. No path to grading data."""
from lock15 import *
def pairs15(n):
    assert n==204
    v=np.arange(n).reshape(2,-1).T.copy()
    v[::2]=v[::2,::-1]
    return v
def occlude15():
    return np.broadcast_to(((np.arange(384)-40)%128<36)[None],(384,384))
def montage15(pictures):
    pairs=pairs15(len(pictures))
    out=np.full((len(pairs),384,384,3),149,'u1')
    for i,(u,v)in enumerate(pairs):
        for j,ix in enumerate((u,v)):
            out[i,96:288,192*j:192*j+192]=cv2.resize(pictures[ix],(192,192),interpolation=cv2.INTER_AREA)
    return out
def combine15(bank,model,rgb,address,objectid):
    assert len(address)==len(objectid)
    inputdata=query15(model,rgb,controls=True)
    feed={k:torch.as_tensor(v,device='cuda')for k,v in inputdata.items()}
    feed.update(keys=bank['keys'],include=bank['include'],index=torch.as_tensor(address,device='cuda'),request=torch.as_tensor(objectid,dtype=torch.long,device='cuda'))
    assert 'mask'not in feed
    return feed
def infer15(d):
    assert 'mask'not in d
    return {k:predict15(asset15(k)if k in METHOD15 else k,d)for k in NAMES15}
def compute15(tag,d):
    obs=infer15(d)
    keep15(tag,{k:obs[k].cpu().numpy()for k in NAMES15})
    return obs
def solved15(rolling,optical,fg,x,cam,tag):
    p=rolling['pose']
    base=solve15(x,cam,p,fg,'zero_init')
    angled=solve15(x,cam,p,fg,'ray_init')
    final=ranged15(x,cam,p,fg,tag)
    for label,entry in [('unprojected',base),('ray',angled),('final',final)]:
        for k,v in entry.items():optical[label+'__'+k]=v
@torch.no_grad()
def run15():
    start=perf_counter();cv2.setNumThreads(1);torch.set_num_threads(2)
    plan=locked15()
    assert not PRED15.exists()and not (IMG15/'truth.json').exists()
    data,meta=join15('test')
    n=len(meta['group']);assert n==204
    seqs=entities15('test')
    raw=np.concatenate([incoming15(s)for _,s in seqs])
    groups=meta['group']
    assert np.array_equal(data['request'].cpu().numpy(),groups)
    obs=compute15('raw',data)
    enc=encoders15()
    ix=pairs15(n)
    ask=groups[ix.reshape(-1)]
    assert np.all(ask[0::2]!=ask[1::2])
    compute15('pair',combine15(data,enc,montage15(raw),np.repeat(np.arange(len(ix)),2),ask))
    part=raw.copy();part[:,occlude15()]=np.uint8([145,103,80])
    covered=compute15('cover',combine15(data,enc,part,np.arange(n),groups))
    del enc,data
    oc=load_oc()
    print('observed',len(raw),'pair, masked, original',round(perf_counter()-start,1),flush=True)
    for i,(_,name)in enumerate(seqs):
        key='phone-'+name
        if cached15(key):continue
        sel=groups==i;mesh=mesh15('test',i)
        x=footprint15(mesh);cache={}
        masks={k:obs[k][sel]for k in ('previous','image','target')}
        reduced=covered['target'][sel]
        for route,r in camera_data15(oc,masks,raw[sel],mesh):
            cache.update({route+'__'+k:v for k,v in r.items()})
            if route.endswith('free')or route=='previous':
                fg=masks[route.split('_')[0]].cpu().numpy()
                extra={}
                solved15(r,extra,fg,x,K15(),plan['ranges'])
                cache.update({route+'__'+k:v for k,v in extra.items()})
        # Occlusions introduced in pixel space only. The inference code has no occlusion masks.
        model=Free15(Neutral15(mesh))
        q=radio15(reduced,part[sel])
        r=record_pose15(model,q,screen(oc,q))
        extra={}
        solved15(r,extra,reduced.cpu().numpy(),x,K15(),plan['ranges'])
        cache.update({'cover__'+k:v for k,v in {**r,**extra}.items()})
        keep15(key,cache)
        print('pose',i+1,name,len(r['map']),round(perf_counter()-start,1),flush=True)
if __name__=='__main__':run15()
