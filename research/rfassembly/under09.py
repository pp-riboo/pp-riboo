"""Per-site evidence: compare the intact surface and the next exposed material after removing only that part."""
from peel09 import *
from instance09 import instances9,pool_instance,owner_scores,Owner9,label9
from decision09 import sealed9,heads9,heat9,observable_flags,pack_prediction
from pose09 import F,grid9,sample9
from occlusion09 import load_meta
from safetensors.torch import save_file,load_file
def render_colors(z,colors):
    raw=z.permute(0,3,1,2).float()
    def unpack(i):
        ids=raw[:,i].long()
        m=(ids>0).float()[:,None]
        tint=colors[ids].permute(0,3,1,2)
        rgb=(tint*(raw[:,i+1:i+2]/206.)+.2*raw[:,i+2:i+3])/255
        return F.avg_pool2d(torch.cat([m,rgb.clip(0,1)],1),2)
    return unpack(0),unpack(3)
def resample_layers(z,palette,obs,cover):
    layer,lower=render_colors(z,palette)
    b=len(z)
    # Search small image registration errors; mask controlled occluders in both objective and outputs.
    params=gpu9([[x,y,k] for x in (0,-.027,.027) for y in (0,-.027,.027) for k in (1.,.964,1.036)])
    uv=grid9(48)[None]*params[:,None,None,2:]+params[:,None,None,:2]
    layer_q=sample9(layer,uv.view(1,-1,48,2).expand(b,-1,-1,-1)).view(b,4,len(params),48,48)
    query=F.avg_pool2d(obs,2)[:,:,None]
    active=1.-F.avg_pool2d(cover,2)
    m=query[:,0];p=layer_q[:,0]
    agreement=p*m
    color=(layer_q[:,1:]-query[:,1:]).abs().mean(1)
    cost=(p-m).abs()+agreement*color.clamp_max(.5)*2
    val=(active*cost).sum((2,3))/(active*(p+m)).sum((2,3)).clamp_min(1.)
    val+=.18*(params-gpu9([0,0,1])).abs().sum(1)[None]
    best=val.argmin(1)
    g=grid9(96)[None]*params[best,None,None,2:]+params[best,None,None,:2]
    upper=sample9(layer,g);back=sample9(lower,g)
    owner=F.grid_sample(z[:,:,:,0:1].permute(0,3,1,2).float(),g,mode='nearest',align_corners=False)[:,0].long()
    return upper,back,owner
def new_cues(o,block,front,behind):
    # Lower is the second different part, or background. A visible lower block is not a hole in silhouette.
    rgb=o[:,1:];m=o[:,:1]
    pop=front[:,:1];low=behind[:,:1]
    f=front[:,1:];b=behind[:,1:]
    bright=rgb.mean(1,keepdim=True)
    def err(a,c):
        mae=(a-c).abs().mean(1,keepdim=True)
        angular=1.-F.cosine_similarity(a+.015,c+.015,dim=1)[:,None]
        return (.6*mae+.44*angular).clamp(0,1)
    cost=err(rgb,f)
    other=err(rgb,b)
    contrast=err(f,b)
    agree=(1-m)+1.6*cost*m
    missing=(1-low)*m+low*((1-m)+1.6*other*m)
    gain=agree-missing
    # Evidence reliability suppresses boundaries and near-identical material swaps.
    signal=pop*(1-block)
    observable=(1-low)+low*contrast
    edge=F.max_pool2d(bright,3,1,1)+F.max_pool2d(-bright,3,1,1)
    z=torch.cat([m,low,bright,block,pop,cost,other*low,contrast*low,agree,missing,gain,gain.abs(),
          gain.clamp_min(0),(-gain).clamp_min(0),observable,observable*gain,signal,edge,edge*low,
          (cost>.18).float(),(gain>.14).float(),(gain<-.14).float(),(gain>.36).float(),
          (1-m)*(1-low),low*m,low*(1-m),gain*low,gain*(1-low),cost*m],1)
    return F.avg_pool2d(z,2),F.avg_pool2d(gain*signal,2)[:,0]
def descriptors(x,owner,z,f):
    base,valid,raw=pool_instance(x,owner,z)
    # Weight observability by the same estimated block mask that is available on a new query.
    active=1-x[:,48:49]
    visible=owner*active
    core=visible*F.avg_pool2d(owner,3,1,1)
    ring=(F.max_pool2d(owner,7,1,3)-F.max_pool2d(owner,3,1,1)).clamp_min(0)*active*x[:,53:54]
    def avg(w,u):
        a=w.flatten(2)
        return (a@u.flatten(2).transpose(1,2))/a.sum(2,keepdim=True).clamp_min(.001)
    a=avg(visible,f);b=avg(core,f);c=avg(ring,f)
    q=torch.cat([a,b,a-c,(avg(visible,f.square())-a.square()).clamp_min(0).sqrt()],2)
    return torch.cat([base,q],2),valid,raw
@torch.no_grad()
def under_fields(key,x,obs,block,raw_layers,h):
    c=gpu9(surfaces(key)[3])
    nums=len(c)-1
    records=[]
    for p in range(0,len(x),12):
        s=slice(p,p+12)
        raw=torch.tensor(raw_layers[s],device='cuda')
        up,down,ids=resample_layers(raw,c,obs[s],block[s])
        owner=instances9(ids) if ids.max()>0 else x.new_zeros(len(ids),1,48,48,dtype=torch.float32)
        cues,gain=new_cues(obs[s],block[s],up,down)
        a,b,raw=descriptors(x[s].float(),owner,h[s],cues)
        records.append([F.pad(a,(0,0,0,nums-a.shape[1])),F.pad(b,(0,nums-b.shape[1])),F.pad(raw,(0,nums-raw.shape[1])),ids,gain])
    return dict(zip(('x','valid','raw','ids','gain'),map(torch.cat,zip(*records))))
def learn_fields(split):
    assert split in ('train','dev')
    table=read09(L9/f'{split}-layers.json')
    assert table['source']==sha09(A/'peel09.py')
    meta=[];X=[];ok=[];raw=[]
    for key,(file,digest) in zip(families(split),table['files']):
        path=L9/file;name=path.stem
        assert digest==sha09(path)
        with np.load(D9/f'{name}-open.npz') as f:x=torch.tensor(f['x'],device='cuda')
        label=load_meta(name)[0]
        h=heat9(heads9(),x)[:,0]
        reg=load_reg(name)
        with np.load(path) as f:result=under_fields(key,x,reg['obs'],reg['cover'],f['z'],h)
        X.append(result['x']);ok.append(result['valid']);raw.append(result['raw'])
        for r in label:r.update(arm='pose',file=name)
        meta.extend(label)
    num=max(a.shape[1] for a in X)
    pad=lambda s:torch.cat([F.pad(t,(0,0,0,num-t.shape[1]) if t.ndim==3 else (0,num-t.shape[1])) for t in s])
    feat=pad(X)
    assert torch.isfinite(feat).all()
    return dict(rows=meta,x=feat,valid=pad(ok),raw=pad(raw))
def train_one(d,seed):
    torch.manual_seed(seed);x=d['x'];valid=d['valid']
    fit=Owner9(x.shape[2]).cuda()
    fit.mean.copy_(x[valid].mean(0));fit.scale.copy_(x[valid].std(0).clamp_min(.005))
    optimizer=torch.optim.AdamW(fit.parameters(),lr=.0025,weight_decay=.04)
    lr=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0025,total_steps=700)
    t,y=label9(d)
    pos=torch.where((y&valid).any(1))[0]
    hidden=torch.as_tensor([j for j,r in enumerate(d['rows']) if r['kind']=='hidden' and r['label']==0],device='cuda')
    assert (t[pos-1]==0).all()
    groups=[]
    for step in range(1,701):
        fit.train()
        n=54
        pair=pos[torch.randint(len(pos),(n,),device='cuda')]
        ids=torch.cat([pair,pair-1,hidden[torch.randint(len(hidden),(20,),device='cuda')]])
        v=valid[ids]
        prob=fit(x[ids]).masked_fill(~v,-24.)
        good=prob[:n].gather(1,t[pair,None]-1)[:,0]
        bad=prob.masked_fill(y[ids],-24.).amax(1)
        margin=.9+torch.maximum(bad[:n],bad[n:2*n])-good
        loss=F.softplus(-good).mean()+1.1*F.softplus(bad).mean()+.60*F.softplus(margin).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(fit.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();lr.step()
        if step in (80,160,280,460,700):
            path=L9/f'changed-{seed}-{step}.safetensors'
            assert not path.exists()
            save_file(fit.state_dict(),str(path))
            groups.append(path.name)
    return groups
def load_under(files):
    models=[]
    for f in files:
        state=load_file(str(L9/f))
        net=Owner9(len(state['scale'])).cuda()
        net.load_state_dict(state)
        models.append(net.eval())
    return models
def development(data,nets):
    scores=owner_scores(nets,data)
    u,ix=scores.max(1)
    s=u.cpu().numpy();best=ix.cpu().numpy()+1
    y=np.array([r['label'] for r in data['rows']])
    kind=np.array([r['kind'] for r in data['rows']])
    g=np.array([r['target'] for r in data['rows']])
    # Same caps as 09's camera-inferred instance workflow.
    budgets={'clear':.07,'crop':.10,'partial':.10,'hidden':.06}
    cut=-30.
    for k,tol in budgets.items():
        neg=np.sort(s[(y==0)&(kind==k)])
        cut=max(cut,float(neg[-1-max(1,int(len(neg)*tol))]))
    cut+=.0001
    alert=s>=cut;stats={};score=[]
    for k in budgets:
        pos=(kind==k)&(y==1);neg=(kind==k)&(y==0)
        a=alert[pos];hit=best[pos]==g[pos]
        stats[k]=dict(fp=int(alert[neg].sum()),top=int(hit.sum()),tp=int(a.sum()),exact=int((a&hit).sum()))
        if k!='hidden':score.append(float(.28*a.mean()+.52*(a&hit).mean()+.20*hit.mean()-.45*alert[neg].mean()))
    return dict(summary=stats,utility=float(np.mean(score)),threshold=cut)
def train_under():
    assert not (L9/'locked.json').exists() and not (L9/'under.json').exists()
    torch.set_num_threads(2);sealed9()
    dev=learn_fields('dev');data=learn_fields('train')
    print('slots',data['x'].shape,int(data['valid'].sum()),flush=True)
    seeds=[train_one(data,s) for s in [93001,93022,93043]]
    results=[]
    for files in zip(*seeds):
        v=development(dev,load_under(files))
        results.append(dict(**v,files=list(files)))
        print('layers',round(v['utility'],4),[v['summary'][k]['exact'] for k in ('clear','partial','crop')],flush=True)
    save09(L9/'under.json',dict(options=results,selected=max(results,key=lambda r:r['utility'])))
if __name__=='__main__':train_under()
