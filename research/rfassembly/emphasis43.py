"""Hard design confusions and a visible-fragment metric on one RF-DETR-Seg Small encoder."""
from lessons43 import *
from collections import defaultdict
LOSS43=dict(temp=.083,temperature_pair=.078,min_gap=.10,hard=.175,proxy=.14,boost=1.0,
          principle='Axes and observed part names create pairs in training only. Increase the separation between the visible fragment and the most similar wrong full CAD rendering in-batch and the nearest different train-only prototype. Protect ordinary examples, full-size boxes and masks by joint replay. No automatic decisions or images from grade partitions.')
def fresh43():
    current,old=reload26('joint')
    torch.manual_seed(SEED43)
    h=Identity20(len(codes43())).cuda()
    v=old.state_dict();codes=v.pop('codebook')
    z=h.load_state_dict(v,strict=False)
    assert z.missing_keys==['codebook']and not z.unexpected_keys
    with torch.no_grad():h.codebook[:len(codes)].copy_(codes)
    groups=optimizer_groups(current.net,h,True)
    segments=[]
    for k,x in current.net.named_parameters():
        if not k.startswith('backbone.'):
            x.requires_grad_(True);segments.append(x)
    pool=dict(identity=groups[0],dino=groups[1],projection=groups[2],segment=segments)
    assert [len(t)for t in pool.values()]==[22,56,26,175]
    assert [sum(x.numel()for x in t)for t in pool.values()]==[1701667+256*(len(codes43())-694),5326464,1444864,7827529]
    assert len({id(x)for t in pool.values()for x in t})==sum(len(t)for t in pool.values())
    return current,h,pool
def models43():
    w,h,g=fresh43()
    orig,_=reload26('joint');orig.net.requires_grad_(False).eval()
    tmp,criterion=rf21.model(START21/'detector.safetensors')
    del tmp
    assert trunk21(orig.net)==trunk21(w.net)
    return w,h,g,orig,Sparse25(criterion)
def loss43(arm,wrapper,head,teacher,pixels,truth,weights,dims):
    assert arm in ARMS43
    n=32
    with torch.no_grad():old=teacher(pixels[2*n:])
    features=wrapper(pixels)
    out=head(features);v=out['value']
    same=truth[:,None]==truth[None,:];diag=torch.eye(len(v),device=v.device,dtype=torch.bool)
    positive=same&~diag
    scores=(v@v.T/LOSS43['temp']).masked_fill(diag,-1.e3)
    npos=positive.sum(1)
    l=-(scores.log_softmax(1)*positive).sum(1)/npos.clamp(min=1)
    supervised=(l*weights).sum()/((npos>0)*weights).sum().clamp_min(1)
    cls=out['cls']
    ce=(F.cross_entropy(24.*cls,truth,reduction='none',label_smoothing=.018)*weights).mean()
    prior=F.smooth_l1_loss(out['geometry'],dims[truth],beta=.50)
    pair=(1.-(v[:n]*v[n:2*n]).sum(-1))*weights[:n]
    consistency=torch.stack([(1.-(unit20(a[2*n:])*unit20(b)).sum(1)).mean()for a,b in zip(features[:2],old[:2])]).mean()
    base=.64*ce+.30*supervised+.14*prior+.27*pair.mean()+.70*consistency
    choices=v[:n]@v[n:2*n].T
    yes=choices.diagonal()
    other=choices.masked_fill(same[:n,n:2*n],-2.).amax(1)
    t=LOSS43['temperature_pair']
    # Uncertain fragments are given more attention while preserving the minimum visibility gate.
    visibility=weights[:n]
    amplify=1.+LOSS43['boost']*(1.-visibility)
    factor=amplify*visibility
    hard=(factor*F.softplus((other-yes+LOSS43['min_gap'])/t)).mean()
    target=truth[:n,None]
    right=cls[:n].gather(1,target).squeeze(1)
    wrong=cls[:n].scatter(1,target,-2.).amax(1)
    boundary=(factor*F.softplus((wrong-right+.045)/t)).mean()
    total=base+LOSS43['hard']*hard+LOSS43['proxy']*boundary if arm=='rank'else base
    measures=torch.stack([total,ce,supervised,prior,pair.mean(),consistency,(cls[:n].argmax(1)==truth[:n]).float().mean(),hard,boundary,(yes>other).float().mean()]).detach()
    return total,measures
def smoke43():
    seed25(SEED43)
    w,h,pool,old,criterion=models43()
    data,order,manifest=updates43()
    print('trainables',[(k,len(x),sum(t.numel()for t in x))for k,x in pool.items()],'classes',len(codes43()),'mask schedule',len(order),flush=True)
    assert set(order[i][0]for i in range(len(order)))=={'new','real','render','spread','replay'}
    d=extended43();sets,signatures=plan43(d)
    print('planned',signatures,flush=True)
    i,j=sets[0]
    w.net.eval();h.train()
    first=moments43(d,i[0],j[0])
    torch.manual_seed(SEED43+13)
    objective,_=identification26(w,h,old,*first,d.depth)
    w.net.zero_grad();h.zero_grad()
    torch.manual_seed(SEED43+13)
    repeat,r=loss43('repeat',w,h,old,*first,d.depth)
    assert torch.allclose(repeat,objective,atol=1e-5,rtol=1e-5)
    del repeat,objective
    args=moments43(d,i[-1],j[-1])
    obj,detail=loss43('rank',w,h,old,*args,d.depth);obj.backward()
    assert torch.isfinite(detail).all()
    assert all(x.grad is None for x in pool['segment'])
    new=next(cycle43(data,[q for q in order if q[0]=='new'][:4],manifest))
    mask=mask_step26(w.net,criterion,new)
    (mask*.075).backward()
    for name,group in pool.items():
        assert all(x.grad is not None and torch.isfinite(x.grad).all()for x in group)
        print(name,len(group),sum(bool(x.grad.abs().max()>0)for x in group),'nonzero',flush=True)
    assert all(x.grad is None for x in old.net.parameters())
    print('valid baseline and separation objective',r.tolist(),detail.tolist(),float(mask.detach()),flush=True)
if __name__=='__main__':smoke43()
