"""Connected-subassembly experiment. Learn which nominal surface is missing, or none."""
from render10 import *
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file

def gpu(a):
    return torch.as_tensor(a,device='cuda')

@torch.no_grad()
def slots(data):
    # Invariant to renumbering the slots. No class labels or target area annotations.
    desc=gpu(data['desc']).float()
    ids=gpu(data['ids']).long()
    scores=gpu(data['prev']).float()
    ok=gpu(data['valid']).bool()
    inp=gpu(data['heat_input']).float()
    cover=inp[:,16]
    h=gpu(data['z']).float()
    g=gpu(data['gain']).float()
    n,k=ok.shape
    assert inp.shape==(n,27,48,48)
    obj=inp[:,18]
    active=1-cover
    flag=torch.where(F.avg_pool2d(cover[:,None],4).flatten(1).amax(1)>.5,2,
        ((inp[:,17]>.95)&(inp[:,18:20].amax(1)>.10)).flatten(1).any(1).int())
    valid=(obj.sum((1,2))>=12)&(inp[:,15].flatten(1).amax(1)>=.60)
    owner=F.avg_pool2d((ids[:,None]==torch.arange(1,k+1,device='cuda')[None,:,None,None]).float(),2)
    live=owner*active[:,None]
    near=F.max_pool2d(owner,3,1,1)
    ring=(F.max_pool2d(owner,9,1,4)-near).clamp_min(0)*active[:,None]*obj[:,None]
    core=live*F.avg_pool2d(owner,5,1,2)
    large=F.avg_pool2d(g[:,None],5,1,2)[:,0]
    edge=torch.logit(obj.clamp(.01,.99))
    z=torch.stack([g,h/6,large,(g>.14).float(),(g<-.14).float(),(h>0).float(),
        g*torch.sigmoid(h),g.clamp_min(0),(-g).clamp_min(0),g*edge,torch.sigmoid(h+2*g),
        g.clamp_min(0)*torch.sigmoid(h),g.abs(),inp[:,19],inp[:,20],inp[:,21]],1)
    def weighted(a):
        m=a.flatten(2)
        return m@z.flatten(2).transpose(1,2)/m.sum(-1,keepdim=True).clamp_min(.001)
    inner=weighted(live);adjacent=weighted(ring)
    peaks=[]
    for field in [g,h/7,g+torch.sigmoid(h),large]:
        p=((field[:,None]+.7*torch.log(live.clamp_min(1e-5))).flatten(2)).topk(6,dim=2).values
        peaks.extend([p[:,:,0],p[:,:,:3].mean(2),p.mean(2)])
    contrast=inner-adjacent
    x=torch.cat([desc,inner,weighted(core),contrast,torch.stack(peaks,2),scores[:,:,None].clamp(-7,7)],2)
    assert torch.isfinite(x).all()
    return dict(x=x,ok=ok,prev=scores,usable=valid,flag=flag)

def samples_fit(split):
    assert split in ('train','dev')
    groups=[];rows=[]
    for _,i,_,n in recs10(split):
        with sample10(split,i)as a:
            bank=slots(a)
        info,gt=truth10(split,i)
        assert len(info)==len(bank['ok'])==n and all(r['label']==j%2 for j,r in enumerate(info))
        assert all(info[j]['slot']==info[j+1]['slot']for j in range(0,n,2))
        rows.extend(info);groups.append(bank)
    k=max(a['ok'].shape[1]for a in groups)
    def uniform(x):
        if x.ndim==1:return x
        return F.pad(x,(0,0,0,k-x.shape[1])if x.ndim==3 else (0,k-x.shape[1]))
    z={k0:torch.cat([uniform(d[k0])for d in groups]) for k0 in groups[0]}
    z.update(label=gpu([r['label']for r in rows]).bool(),expected=gpu([r['slot']for r in rows]),
             seen=gpu([r['fraction']for r in rows]),mode=np.array([r['mode']for r in rows]))
    return z

class SetHead(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.register_buffer('mu',torch.zeros(d))
        self.register_buffer('sigma',torch.ones(d))
        self.local=nn.Sequential(nn.Linear(d,96),nn.SiLU(),nn.Dropout(.18),nn.Linear(96,40),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(40,20),nn.SiLU())
        self.out=nn.Sequential(nn.Linear(80,32),nn.SiLU(),nn.Dropout(.13),nn.Linear(32,1))
    def forward(self,x,ok):
        a=self.local(((x-self.mu)/self.sigma).clamp(-5,5))
        u=self.context(a)
        use=ok.float()[:,:,None]
        mean=(u*use).sum(1,keepdim=True)/use.sum(1,keepdim=True).clamp_min(1)
        low=u.masked_fill(~ok[:,:,None],-15).amax(1,keepdim=True).clamp_min(-1.)
        q=torch.cat([a,mean.expand_as(u),u-low],2)
        return self.out(q)[:,:,0].masked_fill(~ok,-32.)

def train_slots(data,seed):
    x=data['x'];ok=data['ok'];t=data['expected']-1
    good=data['label']&(data['seen']>=.05)&ok.gather(1,t[:,None])[:,0]&data['usable']
    groups=[torch.where(good&gpu(data['mode']==k))[0] for k in ('clear','partial','crop','random')]
    hidden=torch.where((~data['label'])&gpu(data['mode']=='hidden'))[0]
    assert min(map(len,groups))>16 and len(hidden)>0
    torch.manual_seed(seed)
    net=SetHead(x.shape[2]).cuda()
    net.mu.copy_(x[ok].mean(0));net.sigma.copy_(x[ok].std(0).clamp_min(.01))
    opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.04)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0018,total_steps=900,pct_start=.12)
    def pick(row,n):
        return row[torch.randint(len(row),(n,),device='cuda')]
    files=[]
    for step in range(1,901):
        pair=torch.cat([pick(g,n)for g,n in zip(groups,(20,18,18,8))])
        n=len(pair)
        sel=torch.cat([pair,pair-1,pick(hidden,20)])
        y=t[pair]
        out=net(x[sel],ok[sel])
        pos=out[:n].gather(1,y[:,None])[:,0]
        neg=out[n:2*n].gather(1,y[:,None])[:,0]
        hard=out[:n].scatter(1,y[:,None],-32).amax(1)
        no=out[n:].amax(1)
        target=F.pad(y+1,(0,len(out)-n))
        ce=F.cross_entropy(F.pad(out,(1,0)),target)
        loss=ce+.5*F.softplus(-pos).mean()+.66*F.softplus(no).mean()+.28*F.softplus(hard).mean()
        loss=loss+.45*F.softplus(1.2+torch.maximum(hard,neg)-pos).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step()
        if step in (120,250,430,650,900):
            path=U/f'set-{seed}-{step}.safetensors'
            assert not path.exists()
            save_file(net.state_dict(),str(path));files.append(path.name)
            print('step',seed,step,'loss',round(float(loss.detach()),4),flush=True)
    return files

def open_net(files):
    nets=[]
    for f in files:
        state=load_file(str(U/f))
        model=SetHead(len(state['mu'])).cuda()
        model.load_state_dict(state)
        nets.append(model.eval())
    return nets

@torch.no_grad()
def score_slots(d,nets,ratio=1.):
    x=d['x'];ok=d['ok']
    z=torch.stack([model(x,ok)for model in nets]).mean(0)
    return (z*ratio+(1-ratio)*d['prev']).masked_fill(~ok,-32.)

def develop(d,p,cut=None):
    x,ix=p.max(1)
    s=torch.where(d['usable'],x,-100.).cpu().numpy()
    correct=(ix+1==d['expected']).cpu().numpy()
    mode=d['mode'];pos=d['label'].cpu().numpy();visible=d['seen'].cpu().numpy()>=.05
    budget=dict(clear=.05,partial=.05,crop=.05,hidden=.04,random=.05)
    if cut is None:
        cut=-30.
        for k,f in budget.items():
            vals=np.sort(s[(mode==k)&~pos])
            cut=max(cut,float(vals[-1-int(f*len(vals))])+.0001)
    alarm=s>=cut
    report={};utility=[]
    for k in budget:
        a=(mode==k)&pos&visible;b=(mode==k)&~pos
        z=dict(count=int(a.sum()),fp=int(alarm[b].sum()),controls=int(b.sum()),tp=int(alarm[a].sum()),
            exact=int((alarm&correct)[a].sum()),top=int(correct[a].sum()))
        report[k]=z
        if k=='hidden':continue
        utility.append(((alarm&correct)[a].mean()+.07*alarm[a].mean()+.18*correct[a].mean()-.55*alarm[b].mean())*(1.3 if k in ('partial','crop')else 1.))
    return dict(threshold=cut,utility=float(np.mean(utility)),summary=report)

def fit_slots():
    assert not (U/'model-lock.json').exists() and not (U/'options.json').exists()
    torch.set_num_threads(2)
    dev=samples_fit('dev')
    old=develop(dev,dev['prev'].masked_fill(~dev['ok'],-32.),float(chosen_layer()[1]))
    train=samples_fit('train')
    print('sizes',train['x'].shape,dev['x'].shape,flush=True)
    runs=[train_slots(train,i)for i in (10241,10291,10317)]
    out=[]
    for files in zip(*runs):
        nets=open_net(files)
        for ratio in (1.,.75,.5):
            z=develop(dev,score_slots(dev,nets,ratio))
            out.append(dict(**z,files=list(files),weight=ratio))
    best=max(out,key=lambda r:r['utility'])
    print('dev',round(old['utility'],4),round(best['utility'],4),best['weight'],best['files'][0],flush=True)
    frozen_file(U/'options.json',dict(baseline=old,selected=best,runs=out,images=len(train['x']),validation=len(dev['x']),
        draws_per_update=dict(clear=20,partial=18,crop=18,independent=8,fully_hidden_negatives=20),
        hash=sha09(A/'smallfit10.py')))
if __name__=='__main__':fit_slots()
