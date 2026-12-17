"""A supervised comparison head attached to the fixed RF assembly-04 encoder."""
from features05 import *
from torch import nn
def dataset(ver,s):
    with np.load(W/f'{ver}-{s}.npz',allow_pickle=False) as a:
        return {k:torch.tensor(a[k],device='cuda') for k in ('x','gt','y','nov')}
class PairHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1,38,1,1))
        self.register_buffer('std',torch.ones(1,38,1,1))
        self.map=nn.Sequential(nn.Conv2d(38,40,1),nn.BatchNorm2d(40),nn.SiLU(),
             nn.Conv2d(40,40,3,padding=1),nn.BatchNorm2d(40),nn.SiLU(),
             nn.Dropout2d(.15),nn.Conv2d(40,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,2,1))
        self.out=nn.Linear(6,3)
    def forward(self,x):
        z=self.map(((x-self.mean)/self.std).clamp(-5,5))
        a=z[:,:,1:15,1:15].flatten(2)
        b=torch.cat([a.mean(2),a.topk(5,dim=2).values.mean(2),a.topk(28,dim=2).values.mean(2)],dim=1)
        return z,self.out(b)
def report(score,covered,y,t):
    m=(score>=t)&~covered
    pos=y==1;neg=y==0;occ=y==2
    tp=int((m&pos).sum());fp=int((m&neg).sum());fo=int((m&occ).sum())
    return dict(normal=int(neg.sum()),missing=int(pos.sum()),artificial_cover=int(occ.sum()),tp=tp,fp=fp,
             cover_alerts=fo,cover_retake=int((covered&occ).sum()),normal_retake=int((covered&neg).sum()),
             missing_retake=int((covered&pos).sum()),precision_clean=round(tp/max(tp+fp,1),5),
             precision_with_covers=round(tp/max(tp+fp+fo,1),5),recall=round(tp/max(1,pos.sum()),5))
def criteria(x):
    value=x['tp']/max(1,x['missing'])-x['cover_alerts']/max(1,x['artificial_cover'])
    value+=.2*(x['cover_retake']/max(1,x['artificial_cover'])-x['normal_retake']/max(1,x['normal']))
    return round(value,7),-x['fp']
@torch.no_grad()
def infer(head,d):
    if head is None:
        s=d['nov'][:,2:14,2:14].flatten(1).topk(6,dim=1).values.mean(1)
        return s.cpu().numpy(),np.zeros(len(s),bool)
    z,logits=head.eval()(d['x'])
    p=logits.softmax(1)
    return p[:,1].cpu().numpy(),(p.argmax(1)==2).cpu().numpy()
def select(head,d):
    score,cover=infer(head,d);y=d['y'].cpu().numpy()
    best=None
    for t in np.unique(np.r_[score,1.01]):
        r=report(score,cover,y,t)
        if r['fp']>.1*r['normal']:continue
        if best is None or (criteria(r),float(t))>(criteria(best['metrics']),best['threshold']):
            best=dict(threshold=float(t),metrics=r)
    return best
def fit():
    seed()
    torch.manual_seed(cfg['seed'])
    assert not (W/'locked.json').exists()
    tr=dataset('04','train');dv=dataset('04','dev')
    head=PairHead().cuda()
    head.mean.copy_(tr['x'].mean((0,2,3),keepdim=True))
    head.std.copy_(tr['x'].std((0,2,3),keepdim=True).clamp_min(.025))
    init={k:p.detach().clone() for k,p in head.named_parameters()}
    opt=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.003)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'],eta_min=.00008)
    counts=torch.bincount(tr['y'])
    weights=(counts.float().mean()/counts).sqrt()
    best=None;log=[];steps=0
    for epoch in range(1,cfg['epochs']+1):
        head.train();losses=[]
        for ix in torch.randperm(len(tr['x']),device='cuda').split(32):
            x=tr['x'][ix];y=tr['y'][ix];g=tr['gt'][ix]
            # Preserve spatial alignment across pair features and masks.
            if torch.rand(()).item()<.5:x=x.flip(-1);g=g.flip(-1)
            maps,logits=head(x)
            labels=g[:,None]*(y[:,None,None,None]==torch.tensor([1,2],device='cuda')[None,:,None,None])
            ce=F.cross_entropy(logits,y,weight=weights)
            dense=F.binary_cross_entropy_with_logits(maps,labels.float(),pos_weight=x.new_tensor([14.,6.])[None,:,None,None])
            p=maps.sigmoid();a=(p*labels).sum((2,3));b=(p+labels).sum((2,3))
            dice=((1-(2*a+1)/(b+1))*(labels.sum((2,3))>0)).sum()/len(x)
            loss=ce+.75*dense+.35*dice
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(loss.item());steps+=1
        lr.step()
        if epoch%5==0:
            choice=select(head,dv)
            rec=dict(epoch=epoch,steps=steps,loss=round(float(np.mean(losses)),5),**choice)
            log.append(rec);print(rec,flush=True)
            if best is None or criteria(rec['metrics'])>criteria(best['metrics']):
                best=rec
                save_file(head.state_dict(),str(W/'paired-head.safetensors'))
    assert all(not torch.equal(p,init[k]) for k,p in head.named_parameters())
    rules={v:select(None,dataset(v,'dev')) for v in roots}
    rules['05']=best
    lock=dict(rules=rules,epochs=log,steps=steps,params=sum(p.numel() for p in head.parameters()),
        base=cfg['parent'],head=sha(W/'paired-head.safetensors'),
        code={p:sha(A/p) for p in ['features05.py','train05.py','prepare05.py','protocol05.json']},
        data={p.name:sha(p) for p in W.glob('*.npz') if p.stem.endswith(('-train','-dev'))},
        mad=sha(W/'mad.json'),pixie=sha(W/'pixie.json'),auto_advance=False)
    save(W/'locked.json',lock)
    print('done',best)
if __name__=='__main__':fit()
