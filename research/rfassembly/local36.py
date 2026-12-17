"""Local pose and re-ranking of the most plausible targets. Compare small groups without a camera calibration file."""
from gallery36 import *
REVIEW36=S36/'review'
RULE36=REVIEW36/'formula.json'
FINDER36=dict(radius=4,anchors=5,final=3,iterations=9,temperature=.40,prior=.19)
def method36():
    assert read09(CONFIG_SEARCH36)==design36()
    return dict(previous=sha09(CONFIG_SEARCH36),parameters=FINDER36,base=LOCAL29,seed=SEED29,code=codes24('local36 gallery36 search36 optimize29 geometry29'),
       procedure='Take the leading candidates of the same color-and-geometry score. Refine five cameras per candidate. Recompute visibility consistency and material correlation in the fitted camera. No true calibration, reference role, target item, expected order or answer used.')
def preferred36(matrix,k):
    return np.argsort(-matrix,axis=1,kind='stable')[:,:k].copy()
def raw36(candidates,ix,obj,k):
    return NS(**{name:f29(v[ix,obj,:k])for name,v in candidates.items()})
def chromatic36(obj,reader,pic,local,focal):
    s=64
    q=obs29(reader.combined)
    n,k=local.score.shape
    patch=damp29(reader.box).clone();patch[:,2]*=1.43
    R=local.rot.flatten(0,1);t=local.t.flatten(0,1)
    uv=patch[:,None,None,:2]+patch[:,None,None,2:]*plane28(s)[None]
    rgb=grid28(F.avg_pool2d(pic,3,1,1),uv)
    support=grid28(q.quality,uv)
    mask=grid28(q.mask,uv)
    value=zbuffer29(obj,R,t,patch.repeat_interleave(k,0),s,30000,focal,True)
    real=pigment36(rgb).repeat_interleave(k,0)
    pred=pigment36(value[:,5:])
    mass=value[:,:1]
    common=mass*support.repeat_interleave(k,0)
    dot=(real*pred).sum(1,keepdim=True)
    background=mask.repeat_interleave(k,0)
    def total(v):return v.sum((1,2,3))
    corr=total((dot-.37)*common)/(total(mass*background)+.10*total(mass)+4.)
    return corr.reshape(n,k)
@torch.inference_mode()
def local36(g,images,d,base,j,subset,lens=FOCAL29,cfg=FINDER36):
    sampler=samples29(g)
    config=dict(LOCAL29,initial=cfg['anchors'],final=cfg['final'],iterations=cfg['iterations'])
    vals=[]
    assert len(subset)>0
    for start in range(0,len(subset),12):
        index=subset[start:start+12]
        # Reader uses only estimated measurements; avoid transferring full sequences to GPU.
        info=reading29({k:a[index]for k,a in d.items()})
        prime=raw36(base,index,j,cfg['anchors'])
        result=advance29(sampler,info,prime,lens,config)
        pic=f29(images[index]).permute(0,3,1,2)/255.
        paint=chromatic36(sampler,info,pic,result,lens)
        merit=result.score+cfg['temperature']*paint+cfg['prior']*prime.score[:,:1]
        order=merit.argsort(dim=1,descending=True,stable=True)
        id=torch.arange(len(order),device='cuda')[:,None]
        out={k:v[id,order].cpu().numpy()for k,v in dict(rank=merit,rot=result.rot,t=result.t,score=result.score,dice=result.dice,normal=result.normal,paint=paint).items()}
        vals.append(out)
    return {k:np.concatenate([d[k]for d in vals])for k in vals[0]}
def recheck36(z):
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(RULE36,method36())
    if z!='dev':assert STRATEGY36.exists()
    base=proposals36(z);images=pictures36(z);obs=photo_observations36(z)
    chosen=preferred36(base['score'][:,:,0],FINDER36['radius'])
    record={};started=perf_counter()
    for j,n in enumerate(projects36(z)):
        rows=np.where((chosen==j).any(1))[0]
        if not len(rows):continue
        output=REVIEW36/z/(n+'.npz');meta=output.with_suffix('.json')
        if not meta.exists():
            values=local36(mobile_mesh36(n),images,obs,base,j,rows)
            h=save30(output,dict(**values,index=rows),S36)
            frozen_file(meta,dict(signature=sha09(RULE36),samples=sha09(GALLERY36/(z+'.json')),hash=h,queries=len(rows)))
        val=read09(meta)
        assert val['signature']==sha09(RULE36)and val['samples']==sha09(GALLERY36/(z+'.json'))and val['hash']==sha09(output)
        record[n]=sha09(meta)
        print(z,j+1,len(projects36(z)),'views',len(rows),int(perf_counter()-started),'s',flush=True)
    frozen_file(REVIEW36/(z+'.json'),dict(registry=sha09(RULE36),targets=record))
def ranked36(z):
    b=proposals36(z)
    doc=read09(REVIEW36/(z+'.json'))
    assert doc['registry']==sha09(RULE36)
    merged={}
    for j,n in enumerate(projects36(z)):
        if n not in doc['targets']:continue
        p=REVIEW36/z/(n+'.npz');meta=p.with_suffix('.json')
        assert doc['targets'][n]==sha09(meta)
        v=load30(p,read09(meta)['hash']);ids=v.pop('index')
        for k,a in v.items():
            if k not in merged:merged[k]=np.full((*b['score'].shape[:2],*a.shape[1:]),-8.,dtype=a.dtype)
            merged[k][ids,j]=a
    assert np.all((merged['rank'][:,:,0]>-6).sum(1)==FINDER36['radius'])
    return merged
def summary36(z):
    base=proposals36(z);r=ranked36(z)
    return dict(geometry=base['score'][:,:,-1],appearance=base['score'][:,:,0],aligned=r['rank'][:,:,0])
def showdev36():
    counts={k:success36(v,y36('dev'))for k,v in summary36('dev').items()}
    print('development',counts,flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='show':showdev36()
        else:recheck36(k)
