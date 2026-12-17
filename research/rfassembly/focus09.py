"""New visible-part scorer. The normal projection is searched only in observable regions."""
from head09 import *
from field09 import visible_data
class Focus09(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.register_buffer('scale',torch.ones(1,64,1,1))
        self.kind=kind
        self.register_buffer('mask',torch.ones(1,64,1,1))
        if kind=='local':
            # No absolute xy location, border indication or fit priors. Useful for new products.
            self.mask[:,[46,47,51,52]]=0.
        if kind=='shape':
            self.mask[:,20:31]=0.;self.mask[:,[46,47,51,52]]=0.
        self.stem=nn.Sequential(nn.Conv2d(64,32,1),nn.SiLU(),nn.Dropout2d(.1),unit(32,32))
        self.context=nn.Sequential(unit(32,32,1 if kind=='local' else 2),nn.Dropout2d(.1),unit(32,24))
        self.out=nn.Sequential(nn.Conv2d(56,24,1),nn.SiLU(),nn.Conv2d(24,2,1))
    def forward(self,x):
        ok=F.max_pool2d(x[:,1:2],5,1,2)[:,0]>.08
        y=self.stem((x/self.scale).clamp(-5,5)*self.mask)
        a,b=self.out(torch.cat([y,self.context(y)],1)).float().unbind(1)
        # Visible edge cells can still contribute even if most of the part is hidden.
        a=a+2.2*torch.log((1.-x[:,48]).clamp_min(.02))
        return a.masked_fill(~ok,-14.),b
def observable_flags(x):
    vals=[]
    for a in x.split(96):
        xx=a.float()
        clip=((xx[:,51]>.95)&(xx[:,53:55].amax(1)>.10)).flatten(1).any(1)
        cover=F.avg_pool2d(xx[:,48:49],4).flatten(1).amax(1)>.5
        score=xx[:,46].flatten(1).amax(1)
        area=xx[:,53].sum((1,2))
        vals.append(torch.stack([clip,cover,score,area],1))
    clip,cover,fit,area=torch.cat(vals).cpu().numpy().T
    flag=np.where(cover==1,2,np.int32(clip))
    return flag,fit,area
def summary_focus(score,hit,sets,flag):
    # Calibrate independently for inferred frame condition. The safety budgets apply jointly across flags.
    # Only the five negative groups listed below define the thresholds. No positive label defines a cut.
    budgets={'normal':1,'extra':1,'cover':1,'pair_partial0':2,'pair_crop0':2}
    # Within each group allow its failures only in the majority regime; conservatively reject in other regimes.
    cuts=[]
    for group in range(3):
        bound=-30.
        for name,n in budgets.items():
            ix=sets[name];use=ix&(flag==group)
            allow=n if use.sum()>ix.sum()//2 else 0
            if use.sum()>allow:
                lim=np.sort(score[use])[-1-allow]
                bound=max(bound,float(lim))
        assert bound>-30
        cuts.append(round(bound,6)+.00001)
    margin=score-np.array(cuts)[flag]
    a=margin>=0
    out={}
    for name,m in sets.items():
        out[name]=[int(a[m].sum()),int((a&hit)[m].sum()),int(hit[m].sum()),int(m.sum())]
    assert all(out[k][0]<=n for k,n in budgets.items())
    ro=sets['raw']
    cl=sets['normal']|sets['extra']
    rp=sets['pair_partial1']|sets['pair_crop1']
    rn=sets['pair_partial0']|sets['pair_crop0']
    ap=sets['pose_clear1']|sets['pose_partial1']|sets['pose_crop1']
    an=sets['pose_clear0']|sets['pose_partial0']|sets['pose_crop0']|sets['pose_hidden0']
    af=sets['fixed_clear1']|sets['fixed_partial1']|sets['fixed_crop1']
    fn=sets['fixed_clear0']|sets['fixed_partial0']|sets['fixed_crop0']|sets['fixed_hidden0']
    auc=auc9(margin,ro,cl);pc=auc9(margin,rp,rn)
    def value(m):return (float(a[m].mean())+float((a&hit)[m].mean())+float(hit[m].mean()))/3
    utility=.30*value(ro)+.26*value(rp)+.13*(value(ap)-a[an].mean())+.06*(value(af)-a[fn].mean())+.15*auc+.10*pc
    return dict(utility=round(float(utility),6),threshold=cuts,raw_auc=round(auc,5),partial_auc=round(pc,5),detail=out,pose_fp=round(float(a[an].mean()),4))
def evalfocus(nets,val,flags):
    h=heat9(nets,val['x'])
    pref=infer_scores(h)
    hit=grid_hits(pref['peaks'],val['y'])
    return summary_focus(pref['scores'],hit,mask_groups(val['rows']),flags)
def netfocus(kind,path):
    net=Focus09(kind).cuda()
    net.load_state_dict(load_file(str(D9/path)))
    return net.eval()
def fitfocus(opt,d,val,flags,sc,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    net=Focus09(opt['name']).cuda().to(memory_format=torch.channels_last)
    net.scale.copy_(sc)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02)
    sched=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.0017,total_steps=480,pct_start=.10)
    pool=trainpool(d)
    logs=[]
    for step in range(1,481):
        net.train()
        ids,n=draw(pool,opt['mix'])
        x=d['x'][ids].float();y=d['y'][ids];label=d['m'][ids].float()
        if rng.random()<.5:x=x.flip(2);y=y.flip(2)
        if rng.random()<.5:x=x.flip(3);y=y.flip(3)
        if rng.random()<.25:x=x.transpose(2,3);y=y.transpose(2,3)
        if rng.random()<.35:
            x[:,46:48]=0
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,b=net(x.contiguous(memory_format=torch.channels_last))
        loss=local_loss(z,b,y,label,n,opt['loc'],opt['rank'])
        # Ranking at the same view and site. Penalize scoring a normal copy just because it is obscured.
        t=y[n:n*2,0]
        t=t/t.sum((1,2),keepdim=True).clamp_min(.001)
        gain=((z[n:2*n]-z[:n])*t).sum((1,2))
        loss=loss+.40*F.softplus(.8-gain).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();sched.step()
        if step in opt['check']:
            path=f'visible-{opt["name"]}-{seed}-{step}.safetensors'
            assert not (D9/path).exists()
            save_file({k:t.contiguous() for k,t in net.state_dict().items()},str(D9/path))
            res=evalfocus([net],val,flags)
            logs.append(dict(seed=seed,step=step,dev=res,file=path))
    return logs
def compare9():
    assert not (D9/'sealed.json').exists()
    torch.set_num_threads(2)
    data=visible_data('train')
    val=visible_data('dev')
    sc=stat9(data['x']);flags=observable_flags(val['x'])[0]
    cfg=[dict(name='local',mix=[7,9,4],loc=1.4,rank=.7),dict(name='context',mix=[9,8,3],loc=1.,rank=1.),
         dict(name='shape',mix=[7,10,3],loc=1.25,rank=1.)]
    for opt in cfg:
        opt['check']=[60,120,210,330,480]
        f=D9/('focus-'+opt['name']+'.json')
        if f.exists():continue
        logs=[]
        for seed in (90341,90344,90351):
            logs.extend(fitfocus(opt,data,val,flags,sc,seed))
            print(opt['name'],seed,'complete',flush=True)
        joint=[]
        for s in opt['check']:
            files=[r['file'] for r in logs if r['step']==s]
            nets=[netfocus(opt['name'],file) for file in files]
            v=evalfocus(nets,val,flags)
            joint.append(dict(step=s,files=files,metric=v))
            print(opt['name'],s,brief(v),v['pose_fp'],flush=True)
        save09(f,dict(opt=opt,individual=logs,joint=joint))
if __name__=='__main__':compare9()
