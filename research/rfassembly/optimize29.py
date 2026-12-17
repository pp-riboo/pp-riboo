"""Full-frame multihypothesis pose refinement with independent camera and RGB evidence only."""
from coarse29 import *
LOCAL29=dict(size=48,crop=1.49,iterations=12,antithetic=5,initial=15,final=6,points=23200,normal=.52,line=.14,render_batch=72)
def observations29(data,config=LOCAL29):
    box=damp29(data.box)
    patch=box.clone()
    patch[:,2]*=config['crop']
    n=config['size']
    grid=box[:,None,None,:2]+plane28(n)[None]*patch[:,None,None,2:]
    broad=grid28(data.combined,grid)
    if hasattr(data,'detail'):
        mid=data.center[:,None,None,:2];scale=data.center[:,None,None,2:]
        loc=(grid-mid)/scale
        fine=grid28(data.detail,loc)
        safety=(1.-loc.abs().amax(-1,keepdim=True)).mul(7.).clip(0.,1.).permute(0,3,1,2)
        broad=broad+.42*data.zoom[:,None,None,None]*safety*(fine-broad)
        broad[:,5:]=unit28(broad[:,5:])
    return NS(target=broad,patch=patch,source=box)
def alignment29(z,fields,config=LOCAL29):
    m,n,line=fields29(z)
    reader=obs29(fields)
    area=m.sum((1,2,3)).clip(min=4.)
    covered=(m*reader.coverage).sum((1,2,3))
    hit=(m*reader.mask).sum((1,2,3))
    true_mass=reader.mask.sum((1,2,3))
    dice=(2.*hit)/((true_mass+area-.32*covered).clip(min=8.))
    norm=(n*reader.norm).sum(1,keepdim=True).clip(-1.,1.)
    adjusted=(norm-.64).clip(-.99,.36)
    score=(m*reader.quality*adjusted).sum((1,2,3))/(hit+.13*area+4.)
    observed=.6*reader.edge+.4*F.max_pool2d(reader.edge,3,1,1)
    # Compare density-normalized seam support rather than rewarding a very busy template.
    seam=(line*(observed-.43*reader.mask)).sum((1,2,3))/(hit+16.)
    cost=dice+config['normal']*score+config['line']*seam
    return torch.stack([cost,dice,score,seam,covered/area],-1)
def score_dynamic29(samples,image,R,box,idx,focal=FOCAL29,config=LOCAL29):
    assert R.ndim==3 and idx.ndim==1
    patches=image.patch[idx]
    t=translation29(samples.hull,R,box,focal)
    stats=[]
    for j in range(0,len(R),config['render_batch']):
        sl=slice(j,j+config['render_batch'])
        z=zbuffer29(samples,R[sl],t[sl],patches[sl],size=config['size'],limit=config['points'],focal=focal)
        stats.append(alignment29(z,image.target[idx[sl]],config))
    quality=torch.cat(stats,0)
    # Do not gain by shifting a visible part outside the evaluated crop.
    span=(box[:,:2]-patches[:,:2]).abs().amax(1)+box[:,2]
    quality[:,0]-=(span/patches[:,2]-.97).clip(min=0.)*.32
    return t,quality
def noise29(iteration,config=LOCAL29):
    # Same symmetric displacements for each proposal. No dependency on image ordering or batch composition.
    rng=np.random.default_rng(SEED29+iteration*31+13)
    n=config['antithetic']
    v=rng.normal(size=(n,6))
    v[0::3,:3]*=.1;v[1::3,3:]*=.15
    # Force the rotation search to include individual camera axes in turn.
    v[-1,:]=0.;v[-1,iteration%6]=1.5
    v*=np.float32([.083,.083,.083,.052,.052,.075])*(.11+.89*(1.-iteration/max(1,config['iterations']-1))**1.55)
    return f29(np.concatenate([v,-v]))
def evolve29(R,B,delta):
    v=exp29(delta[:,:3])
    rot=R[:,None]@v[None]
    shift=B[:,None,:2]+B[:,None,2:]*delta[None,:,3:5]
    size=B[:,None,2:]*delta[None,:,5:6].exp()
    return rot,torch.cat([shift,size.clip(.02,1.3)],-1)
def chosen29(h,k):
    values,order=torch.topk(h.score,k,dim=1,largest=True,sorted=True)
    indices=torch.arange(len(order),device='cuda')[:,None]
    return NS(**{name:a[indices,order]for name,a in vars(h).items()})
@torch.no_grad()
def advance29(samples,data,raw,focal=FOCAL29,config=LOCAL29):
    image=observations29(data,config)
    state=chosen29(raw,config['initial'])
    row=len(data.box);n=config['initial']
    R=state.rot.reshape(-1,3,3);B=state.box.reshape(-1,3)
    idx=torch.arange(row,device=R.device)[:,None].expand(row,n).flatten()
    T,statistics=score_dynamic29(samples,image,R,B,idx,focal,config)
    start=statistics[:,0].clone()
    def stack(z):return z.reshape(row,n,*z.shape[1:])
    for j in range(config['iterations']):
        if j in (4,8):
            left=max(config['final'],(n*2)//3)
            if left<n:
                s=stack(statistics)[:,:,0].topk(left,1).indices
                keep=(s+n*torch.arange(row,device='cuda')[:,None]).flatten()
                R,B,T,statistics,start,idx=[arr[keep]for arr in (R,B,T,statistics,start,idx)]
                n=left
        moves=noise29(j,config)
        d=len(moves)
        test,box=evolve29(R,B,moves)
        shift,metrics=score_dynamic29(samples,image,test.reshape(-1,3,3),box.reshape(-1,3),idx.repeat_interleave(d),focal,config)
        winner,pick=metrics[:,0].view(-1,d).max(1)
        ok=winner>statistics[:,0]
        where=torch.arange(len(ok),device='cuda')
        loc=where*d+pick
        R=torch.where(ok[:,None,None],test[where,pick],R)
        B=torch.where(ok[:,None],box[where,pick],B)
        T=torch.where(ok[:,None],shift[loc],T)
        statistics=torch.where(ok[:,None],metrics[loc],statistics)
    result=NS(rot=stack(R),t=stack(T),box=stack(B),score=stack(statistics[:,0]),
              dice=stack(statistics[:,1]),normal=stack(statistics[:,2]),edge=stack(statistics[:,3]),
              hidden=stack(statistics[:,4]),initial=stack(start))
    assert torch.all(result.score>=result.initial)
    return chosen29(result,config['final'])
def ideal_local29():
    g,m,field,box,raw,r,t=geometry_probe29()
    data=NS(combined=field,box=box)
    tick=perf_counter()
    ref=advance29(m,data,raw)
    a=sepang29(ref.rot,r[:,None]).cpu().numpy()
    print('optimize',len(r),'time',round(perf_counter()-tick,1),'angle first',a[:,0].round(2),'best',a.min(1).round(2))
    x=m.hull
    refpx=project29(x,ref.rot[:,0],ref.t[:,0])[0]
    src=project29(x,r,t)[0]
    error=(src-refpx).norm(dim=2).mean(1)*192.
    print('error',error.cpu().numpy().round(2),'max MB',torch.cuda.max_memory_allocated()>>20,flush=True)
    return ref
if __name__=='__main__':ideal_local29()
