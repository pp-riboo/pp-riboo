"""Objective and inference policy. No supervision, product ID, filename, shot type or synthetic mask inputs."""
from instance09 import *
from functools import lru_cache
@lru_cache(1)
def sealed9():
    state=read09(D9/'sealed.json')
    for k,h in state['code'].items():assert sha09(A/k)==h,k
    for k,h in state['artifacts'].items():assert sha09(D9/k)==h,k
    return state
@lru_cache(1)
def heads9():
    r=sealed9()['primary']
    return [netfocus(r['kind'],f) for f in r['files']]
@lru_cache(3)
def optional9(kind):
    r=sealed9()[kind]
    return [detail_net(r['kind'],f) for f in r['files']]
@lru_cache(1)
def components9():
    r=sealed9()['instance']
    return [owner_network(f) for f in r['files']]
def top_cells(z):
    a=z.clone();result=[]
    freq=torch.arange(48,device='cuda')
    for i in range(3):
        ix=a.flatten(1).argmax(1)
        result.append(ix)
        dist=(freq[None,:]-(ix//48)[:,None]).square()[:,:,None]+(freq[None,:]-(ix%48)[:,None]).square()[:,None,:]
        a.masked_fill_(dist<5**2,-100.)
    return torch.stack(result,1).cpu().numpy()
def pack_prediction(z,score,cut,flag,fit,area,idx=None,runner=None,ranking=None):
    # Weak fit or no visible support is an acquisition problem, not a normal assembly.
    invalid=(fit<.60)|(area<12.)
    margin=np.float64(score)-np.asarray(cut)
    review=(margin>=0)&~invalid
    retake=invalid|((flag!=0)&~review)
    peaks=top_cells(z)
    return dict(score=score,margin=margin,flag=flag,fit=fit,visible_area=area,review=review,retake=retake,
                peak=peaks[:,0],top=peaks,instance=idx,second=runner,rank=ranking,heat=z)
@torch.no_grad()
def predict9(x,mode='primary'):
    # mode selects available input type; it is fixed for the whole call.
    state=sealed9()
    x=x.half()
    if mode=='primary':
        heat=heat9(heads9(),x)
    elif mode in ('image','rgb_pair','texture'):
        r=state[mode]
        heat=heat9(optional9(mode),x)
        if r['weight']!=1:
            assert mode=='texture'
            heat=heat*r['weight']+(1.-r['weight'])*heat9(heads9(),x[:,:64])
    else:raise ValueError(mode)
    flag,fit,area=observable_flags(x)
    cut=np.array(state[mode]['metric']['threshold'])[flag]
    z=heat[:,0]
    return pack_prediction(z,pooled(z).cpu().numpy(),cut,flag,fit,area)
@torch.no_grad()
def dual9(shape,photo):
    from pair09 import reduce_pair
    r=sealed9()['rgb_pair']
    x=reduce_pair(photo,shape,'dual')
    z=heat9(optional9('rgb_pair'),x)[:,0]
    if r['weight']!=1:
        z=r['weight']*z+(1.-r['weight'])*heat9(heads9(),shape)[:,0]
    flag,fit,area=observable_flags(x)
    cut=np.array(r['metric']['threshold'])[flag]
    return pack_prediction(z,pooled(z).cpu().numpy(),cut,flag,np.minimum(fit,observable_flags(shape)[1]),area)
@torch.no_grad()
def component9(x,id_images,arm='pose'):
    assert arm in ['fixed','pose']
    x=x.half()
    flag,fit,area=observable_flags(x)
    z=heat9(heads9(),x)[:,0]
    cut=sealed9()['instance']['cuts'][arm]
    net=components9()
    scores=[];rerank=[];maps=[]
    for i in range(0,len(z),24):
        rk=torch.as_tensor(id_images[i:i+24],device='cuda')
        f=x[i:i+24].float();h=z[i:i+24]
        if rk.max()==0:
            scores.append(torch.full((len(rk),),-20.,device='cuda'))
            rerank.append(torch.zeros((len(rk),3),device='cuda',dtype=torch.long))
            maps.append(h);continue
        owner=instances9(rk)
        emb,valid,raw=pool_instance(f,owner,h)
        s=owner_scores(net,dict(x=emb,valid=valid,raw=raw))
        v,rank=s.topk(min(3,s.shape[1]),1)
        sorted_idx=F.pad((rank+1)*(v>-19.),(0,3-rank.shape[1]))
        scores.append(v[:,0]);rerank.append(sorted_idx)
        a=owner[torch.arange(len(h),device='cuda'),rank[:,0]]
        heat=h+1.8*torch.log((a*(1-f[:,48])).clamp_min(.0001))
        maps.append(torch.where(valid.any(1)[:,None,None],heat,h))
    order=torch.cat(rerank).cpu().numpy()
    return pack_prediction(torch.cat(maps),torch.cat(scores).cpu().numpy(),cut,flag,fit,area,order[:,0],order[:,1],order)
def combine9(parts):
    # Preserve a separate inference per ID vocabulary and excluded hidden targets.
    return {k:None if parts[0][k] is None else (torch.cat if torch.is_tensor(parts[0][k]) else np.concatenate)([a[k] for a in parts])
            for k in parts[0]}
def subset9(a,idx):
    return {k:None if v is None else v[idx] for k,v in a.items()}
def serialize9(p):
    return {k:v.tolist() for k,v in p.items() if v is not None and k!='heat'}
