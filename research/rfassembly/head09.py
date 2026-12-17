"""Spatial missing evidence, learned obstruction and matched-pair ranking. A single input image is enough."""
from data09 import *
from sources09 import A,save09,sha09
from torch import nn
from safetensors.torch import save_file, load_file
def unit(n,k,dilation=1):
    return nn.Sequential(nn.Conv2d(n,k,3,dilation=dilation,padding=dilation,bias=False),nn.BatchNorm2d(k),nn.SiLU())
class Gap09(nn.Module):
    def __init__(self,local=False):
        super().__init__()
        self.local=local
        self.register_buffer('scale',torch.ones(1,48,1,1))
        self.stem=nn.Sequential(nn.Conv2d(48,32,1),nn.SiLU(),nn.Dropout2d(.08),unit(32,32))
        self.scan=nn.Sequential(unit(32,32,1 if local else 2),nn.Dropout2d(.12),unit(32,32,1 if local else 3))
        self.out=nn.Sequential(unit(64,24),nn.Conv2d(24,2,1))
    def forward(self,x):
        # Keep the search within two cells of observed OR expected LEGO.
        ok=F.max_pool2d(x[:,:2].amax(1,keepdim=True),5,1,2)[:,0]>.125
        stem=self.stem((x/self.scale).clamp(-6,6))
        a,b=self.out(torch.cat([stem,self.scan(stem)],1)).float().unbind(1)
        z=a.masked_fill(~ok,-14)
        return z,b
def pooled(z,k=5):
    return z.flatten(1).topk(k,dim=1).values.mean(1)
def stat9(x):
    return torch.stack([a.float().square().mean((2,3)).sum(0) for a in x.split(64)]).sum(0).div(len(x)).sqrt().clamp_min(.012)[None,:,None,None]
def local_loss(z,b,y,label,count,loc=1.,pairw=1.):
    true=y[:,0].flatten(1)
    cover=y[:,1].flatten(1)
    strength=true/true.amax(1,keepdim=True).clamp_min(.001)
    true=true/true.sum(1,keepdim=True).clamp_min(.001)
    logits=z.flatten(1)
    s=pooled(z)
    ce=F.binary_cross_entropy_with_logits(s,label)
    pair=F.softplus(.75+s[:count]-s[count:count*2]).mean()
    # Encourage a peak on the correct footprint in addition to image-level ranking.
    soft=-(F.log_softmax(logits,1)*true).sum(1).mean()
    pos=(true*F.softplus(-logits)).sum(1).mean()
    neg=F.softplus(logits)*(1-strength)
    hard=neg.topk(40,dim=1).values.mean()
    block=F.binary_cross_entropy_with_logits(b.flatten(1),cover,pos_weight=b.new_tensor(9.))
    return .85*ce+(.6*pairw)*pair+loc*(.46*soft+.45*pos+.32*hard)+.48*block
def draw(pool,spec):
    def take(k,n):
        a=pool[k]
        return a[torch.randint(high=len(a),size=(n,),device='cuda')]
    a,n,m=spec
    sel=torch.cat([take('pair',a),take('pose',n),take('fixed',m)])
    one=torch.cat([take(0,8),take(1,8),take(2,4),take('posehidden',2),take('fixedhidden',2)])
    return torch.cat([sel,sel+1,one]),len(sel)
@torch.no_grad()
def heat9(nets,x):
    out=[]
    for block in x.split(80):
        zb=[m.eval()(block.float()) for m in nets]
        out.append(torch.stack([torch.stack(v,1) for v in zb]).mean(0))
    return torch.cat(out)
def infer_scores(heat):
    z,b=heat.unbind(1)
    return dict(scores=pooled(z).cpu().numpy(),peaks=z.flatten(1).argmax(1).cpu().numpy(),
          covered=F.avg_pool2d(b.sigmoid()[:,None],5,1,2).flatten(1).amax(1).cpu().numpy())
def grid_hits(ix,truth):
    cells=(ix//144)*16+(ix%48)//3
    pooled=F.max_pool2d(truth[:,0:1],3).flatten(1).cpu().numpy()
    return pooled[np.arange(len(ix)),cells]>0
def mask_groups(rows):
    def get(**kw):
        mask=np.zeros(len(rows),bool);mask[select09(rows,**kw)]=True
        return mask
    a=get(arm='real')
    d={'raw':a&get(label=1),'normal':a&get(label=0,category='Unicorn'),
       'extra':a&get(label=0,category='Whale'),'cover':a&get(label=2)}
    for j in ('pair','pose','fixed'):
        for typ in ('clear','partial','crop','hidden'):
            if j=='pair' and typ in ('clear','hidden'):continue
            for y in (0,1):
                d[j+'_'+typ+str(y)]=get(arm=j,kind=typ,label=y)
    return d
def auc9(score,pos,neg):
    x=score[pos,None]-score[None,neg]
    return float((np.sum(x>0)+.5*np.sum(x==0))/max(x.size,1))
def dev_metrics(s,hit,sets):
    clean=sets['normal']|sets['extra']
    # Allow one false alert per 15 intact photos per product, one per synthetic cover group
    # and at most one in ten changed-window controls. Cut uses negative scores alone.
    limits={'normal':1,'extra':1,'cover':1,'pair_partial0':2,'pair_crop0':2}
    cut=np.nextafter(np.float32(max(np.sort(s[sets[k]])[-1-n] for k,n in limits.items())),np.float32(np.inf))
    a=s>=cut
    out={}
    for k,m in sets.items():
        out[k]=[int(a[m].sum()),int((a&hit)[m].sum()),int(hit[m].sum()),int(m.sum())]
    overall=sets['raw']
    auc=auc9(s,overall,clean)
    psi=sets['pair_partial1']|sets['pair_crop1']
    ng=sets['pair_partial0']|sets['pair_crop0']
    pc=auc9(s,psi,ng)
    def value(m):return (float(a[m].mean())+float((a&hit)[m].mean())+float(hit[m].mean()))/3
    # Rank on development only. Do not optimize on the provided-pose upper bound.
    utility=.33*value(overall)+.27*value(psi)+.15*value(sets['pose_partial1']|sets['pose_clear1']|sets['pose_crop1'])+.15*auc+.10*pc
    return dict(utility=round(utility,6),threshold=float(cut),raw_auc=round(auc,5),partial_auc=round(pc,5),detail=out)
def assess9(nets,val):
    out=heat9(nets,val['x'])
    pred=infer_scores(out)
    hits=grid_hits(pred['peaks'],val['y'])
    return dev_metrics(pred['scores'],hits,mask_groups(val['rows']))
def brief(v):
    return [v[k] for k in ('utility','raw_auc','partial_auc')]+[v['detail'][k][:3] for k in ('raw','pair_partial1','pair_crop1','pose_clear1','fixed_partial1')]
def learn09(d,val,config,seed,scale,save=True):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    pool=trainpool(d)
    m=Gap09(config['local']).cuda().to(memory_format=torch.channels_last)
    m.scale.copy_(scale)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.03)
    epochs=config['epochs'];steps=30
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=steps*epochs,pct_start=.10)
    records=[]
    for epoch in range(1,1+epochs):
        m.train();ls=[]
        for it in range(steps):
            ix,count=draw(pool,config['mix'])
            x=d['x'][ix].float();y=d['y'][ix];label=d['m'][ix].float()
            if rng.random()<.5:x=x.flip(-1);y=y.flip(-1)
            if rng.random()<.35:x=x.flip(-2);y=y.flip(-2)
            if rng.random()<.25:x=x.transpose(2,3);y=y.transpose(2,3)
            x=x.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,b=m(x)
            loss=local_loss(z,b,y,label,count,config['loc'],config['rank'])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step();sched.step();ls.append(loss.detach())
        if epoch in config['check']:
            v=assess9([m],val)
            filename=f'{config["name"]}-{seed}-{epoch:02}.safetensors'
            if save:
                assert not (D9/filename).exists()
                save_file({k:t.contiguous() for k,t in m.state_dict().items()},str(D9/filename))
            records.append(dict(epoch=epoch,updates=epoch*steps,loss=float(torch.stack(ls).mean()),seed=seed,dev=v,file=filename))
            print(config['name'],seed,epoch,round(records[-1]['loss'],4),brief(v),flush=True)
    return records
def net09(local,filename):
    m=Gap09(local).cuda()
    m.load_state_dict(load_file(str(D9/filename)))
    return m.eval()
base9=dict(name='balance',mix=[7,7,6],local=False,epochs=24,check=[4,8,12,16,20,24],loc=1.,rank=1.)
if __name__=='__main__':
    assert not (D9/'sealed.json').exists()
    torch.set_num_threads(2)
    d=loadset('train');val=loadset('dev');sc=stat9(d['x'])
    for opt in [base9,dict(base9,name='compact',local=True,mix=[8,9,3],loc=1.6,rank=.6),
                dict(base9,name='match',mix=[10,5,5],loc=.75,rank=1.5)]:
        log=D9/(opt['name']+'-dev.json')
        if log.exists():continue
        allresults=[]
        for seed in [90221,90228,90237]:
            allresults.extend(learn09(d,val,opt,seed,sc))
        joint=[]
        for ep in opt['check']:
            nets=[net09(opt['local'],r['file']) for r in allresults if r['epoch']==ep]
            v=assess9(nets,val)
            print('joint',opt['name'],ep,brief(v),flush=True)
            joint.append(dict(epoch=ep,metric=v))
        save09(log,dict(config=opt,records=allresults,joint=joint))
