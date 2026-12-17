"""Compare a high-resolution branch on categories with calibrated multi-view normal RGB."""
from focus09 import *
from detail09 import load_meta
def extra09(name):
    meta,g,b,f=load_meta(name)
    for i,r in enumerate(meta):r.update(arm='pair' if name=='train-extra' else 'blind',file=name,index=i)
    y=F.avg_pool2d(torch.tensor(np.stack([g,b,f],1),device='cuda',dtype=torch.float),2)
    return meta,y
def cameradata(split,detail=True):
    if split=='test':assert (D9/'sealed.json').exists()
    rows=[];X=[];Y=[]
    groups=['real','pair']
    names=[(k,arm) for arm in groups for k in names9(split,arm)]+[(split+('-extra' if split=='train' else '-blind'),None)]
    for name,arm in names:
        if arm is None:r,y=extra09(name)
        else:
            from data09 import targets9
            r,y=targets9(name,arm)
        with np.load(D9/f'{name}-open.npz') as f:x=torch.from_numpy(f['x']).cuda()
        if detail:
            with np.load(D9/f'{name}-detail.npz') as f:x=torch.cat([x,torch.from_numpy(f['x']).cuda()],1)
        assert len(r)==len(x)
        rows.extend(r);X.append(x);Y.append(y)
    x=torch.cat(X);y=torch.cat(Y)
    label=(y[:,0].amax((1,2))>0)
    if split=='train':assert all(r['label']==1 if pos else r['label']!=1 for r,pos in zip(rows,label.tolist()))
    return dict(x=x,y=y,m=label,rows=rows)
class Detail09(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer('scale',torch.ones(1,98,1,1))
        self.register_buffer('mask',torch.ones(1,98,1,1))
        self.mask[:,46:48]=0
        if kind=='silhouette':self.mask[:,64:]=0
        if kind=='invariant':
            self.mask[:,[51,52]]=0;self.mask[:,20:31]=0
        self.base=nn.Sequential(nn.Conv2d(98,24,1),nn.SiLU(),nn.Dropout2d(.18),unit(24,24))
        self.tail=nn.Sequential(unit(24,24,2),nn.Dropout2d(.10),unit(24,16))
        self.out=nn.Sequential(nn.Conv2d(40,16,1),nn.SiLU(),nn.Conv2d(16,2,1))
    def forward(self,x):
        u=self.base((x/self.scale).clamp(-6,6)*self.mask)
        z,b=self.out(torch.cat([u,self.tail(u)],1)).float().unbind(1)
        # Mark features near a visible object as valid, even when camera pose drifts slightly.
        ok=F.max_pool2d(x[:,:2].amax(1,keepdim=True),5,1,2)[:,0]>.14
        z=z+1.8*torch.log((1.-x[:,48]).clamp_min(.02))
        return z.masked_fill(~ok,-14),b
def surface_report(h,val,fl):
    pred=infer_scores(h)
    hits=grid_hits(pred['peaks'],val['y'])
    s=pred['scores'];rows=val['rows']
    sets=mask_groups(rows)
    # Use exactly the same development-only calibration as for the other branch.
    # CAD bins do not apply to this branch and must not enter its selection.
    budgets={'normal':1,'extra':1,'cover':1,'pair_partial0':2,'pair_crop0':2}
    cuts=[]
    for g in range(3):
        bound=-30.
        for name,n in budgets.items():
            b=sets[name];u=b&(fl==g)
            n0=n if u.sum()>b.sum()//2 else 0
            if u.sum()>n0:bound=max(bound,float(np.sort(s[u])[-1-n0]))
        assert bound>-30
        cuts.append(round(bound,6)+.00001)
    margin=s-np.array(cuts)[fl];a=margin>=0
    stats={}
    def report(key,mask):
        stats[key]=[int(a[mask].sum()),int((a&hits)[mask].sum()),int(hits[mask].sum()),int(mask.sum())]
    for k,mask in sets.items():
        if mask.any():report(k,mask)
    assert all(stats[k][0]<=v for k,v in budgets.items())
    blind=np.array([r['arm']=='blind' for r in rows])
    true=np.array([r['label']==1 for r in rows])
    vis=np.array([(r['visible'] or 0) for r in rows])
    bp=blind&true&(vis>=.05)
    bn=blind&~true
    report('blind_visible',bp);report('blind_clear_negative',bn)
    report('blind_partial_site',bp&(vis<=.85))
    report('blind_hidden_site',blind&true&(vis<.05))
    p=sets['raw'];n=sets['normal']|sets['extra']
    q=sets['pair_partial1']|sets['pair_crop1']
    g=sets['pair_partial0']|sets['pair_crop0']
    auc=auc9(margin,p,n);pair_auc=auc9(margin,q,g);blind_auc=auc9(margin,bp,bn)
    def u(v):return (float(a[v].mean())+float((a&hits)[v].mean())+float(hits[v].mean()))/3
    utility=.31*u(p)+.24*u(q)+.15*(u(bp)-a[bn].mean())+.12*auc+.11*pair_auc+.07*blind_auc
    return dict(utility=round(float(utility),6),threshold=cuts,raw_auc=round(auc,5),partial_auc=round(pair_auc,5),
                blind_auc=round(blind_auc,5),detail=stats)
def open_ranks():
    candidates=[]
    for kind in ('shape','local','context'):
        for r in read09(D9/f'focus-{kind}.json')['joint']:
            candidates.append(dict(**r,kind=kind))
    return sorted(candidates,key=lambda r:-r['metric']['utility'])
def detail_net(kind,filename):
    net=Detail09(kind).cuda()
    net.load_state_dict(load_file(str(D9/filename)))
    return net.eval()
def trained_surface(d,val,scale,seed,kind,check):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    m=Detail09(kind).cuda().to(memory_format=torch.channels_last)
    m.scale.copy_(scale)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.0016,weight_decay=.035)
    sch=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0016,total_steps=max(check))
    pool=trainpool(d)
    def draw(k,n):
        src=pool[k]
        return src[torch.randint(len(src),(n,),device='cuda')]
    filenames={}
    for step in range(1,max(check)+1):
        m.train()
        pair=draw('pair',16);n=len(pair)
        ids=torch.cat([pair,pair+1,draw(1,9),draw(0,10),draw(2,5)])
        x=d['x'][ids].float();y=d['y'][ids];label=d['m'][ids].float()
        if rng.random()<.50:x=x.flip(2);y=y.flip(2)
        if rng.random()<.50:x=x.flip(3);y=y.flip(3)
        if rng.random()<.50:x=x.transpose(2,3);y=y.transpose(2,3)
        x=x.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,b=m(x)
        loss=local_loss(z,b,y,label,n,1.20,1.)
        t=y[n:n*2,0];t=t/t.sum((1,2),keepdim=True).clamp_min(.001)
        site=((z[n:2*n]-z[:n])*t).sum((1,2))
        loss=loss+.45*F.softplus(.6-site).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();sch.step()
        if step in check:
            name=f'surface-{kind}-{seed}-{step}.safetensors'
            assert not (D9/name).exists()
            save_file({k:t.contiguous() for k,t in m.state_dict().items()},str(D9/name))
            filenames[step]=name
    return filenames
def surface_fit():
    assert not (D9/'sealed.json').exists()
    torch.set_num_threads(2)
    d=cameradata('train');val=cameradata('dev')
    sc=stat9(d['x']);fl=observable_flags(val['x'])[0]
    lead=open_ranks()[0]
    base=heat9([netfocus(lead['kind'],f) for f in lead['files']],val['x'][:,:64])
    v=surface_report(base,val,fl)
    print('baseline',lead['kind'],lead['step'],v['utility'],v['detail']['blind_visible'],flush=True)
    if not (D9/'surface-base.json').exists():save09(D9/'surface-base.json',dict(**lead,compare=v))
    check=[60,120,210,320,450]
    for kind in ['surface','silhouette','invariant']:
        path=D9/f'surface-{kind}.json'
        if path.exists():continue
        groups=[]
        for seed in (90441,90445,90448):
            groups.append(trained_surface(d,val,sc,seed,kind,check))
            print(kind,seed,flush=True)
        results=[]
        for step in check:
            files=[r[step] for r in groups]
            z=heat9([detail_net(kind,file) for file in files],val['x'])
            for weight in (.5,1.):
                v=surface_report(weight*z+(1.-weight)*base,val,fl)
                results.append(dict(kind=kind,step=step,files=files,weight=weight,metric=v))
        save09(path,results)
        r=max(results,key=lambda r:r['metric']['utility']);v=r['metric']
        print('best dev',kind,r['step'],r['weight'],v['utility'],v['partial_auc'],[v['detail'][k] for k in ['raw','pair_partial1','pair_crop1','blind_visible','blind_clear_negative']],flush=True)
if __name__=='__main__':surface_fit()
