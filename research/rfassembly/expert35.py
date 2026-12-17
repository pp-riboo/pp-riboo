"""Part verification, local measurement, and matched removal experiment.
The two paths use the same number of trainable weights. Only the availability of the revealed layer differs.
"""
from stable33 import deterministic33
from regions35 import *
from dense28 import Body28,branch28,unit28
import torch.nn.functional as F
from torch import nn
RESEARCH35=dict(program='Part verification with a common RF-DETR-Seg Small / internal DINOv2 observation and a 48-pixel point head. Upper is the ablation. Behind gets structural evidence under the expected surface. No part, product, view or file IDs pass to the network.',
    dropout_color=.44,seed=353041,predict='Report only a projected site. Combine the learned per-site change logit with the local peak. Re-cut on the same development nominal budget for each method.',
    objective='Local intact/changed/occluded/misaligned classification, balanced site evidence, ranking hardest other visible instance per image, point localization. No appearance-only guarantee that an assembly is complete.')
def norm35(x):return unit28(x*2.-1.)
def shade35(x):
    lum=x.mean(1,keepdim=True)
    return (x-lum)/(lum+.21)
def contrast35(x):
    return F.max_pool2d(x,3,1,1)+F.max_pool2d(-x,3,1,1)
def input35(raw,scale,area,with_back,with_color,training=False):
    """Input tensor in CHW, RGB and normal fields stored with affine byte encoding."""
    assert raw.shape[1:]==(28,PATCH35,PATCH35)
    z=raw.float()*(1./255.)
    n=len(z)
    photo=z[:,:3]
    fg,full,blocked,line,reliability=z[:,3:8].split(1,1)
    measured=norm35(z[:,8:11])
    object_mask=z[:,18:19]
    normal=norm35(z[:,11:14])*object_mask
    nominal=z[:,14:17]
    depth=(z[:,17:18]*2.-1.)*object_mask
    rear=z[:,26:27]*float(with_back)
    underneath=norm35(z[:,19:22])*rear
    next_color=z[:,22:25]*float(with_back)
    separation=((z[:,25:26]-z[:,17:18])*3.).clip(0.,1.)*rear
    site=z[:,27:28]
    available=torch.ones_like(site[:,:,:1,:1])*float(with_color)
    known=available*float(with_back)
    if training:
        a=torch.rand((n,10,1,1),device=z.device)
        available=available*(a[:,:1]>=RESEARCH35['dropout_color'])
        known=available*float(with_back)
        photo=(photo*(.86+.27*a[:,1:4])+(.065*a[:,4:5]-.032)).clip(0.,1.)
        photo=photo.pow(.78+.47*a[:,5:6])
        photo=(photo+.022*a[:,6:7].square()*torch.randn_like(photo)).clip(0.,1.)
        # Geometric transforms, including the normal directions, are handled in run35.
    a1=((scale.log()-4.36)*.70)[:,None,None,None].expand_as(site)
    a2=((area.log()-5.86)*.41)[:,None,None,None].expand_as(site)
    mark=available*object_mask;bottom=known*rear
    choose=(measured*normal).sum(1,keepdim=True)*fg
    agree=(measured*underneath).sum(1,keepdim=True)*fg
    value=photo.mean(1,keepdim=True)
    edge=contrast35(photo).mean(1,keepdim=True)
    gradient=contrast35(normal).abs().mean(1,keepdim=True)
    local=F.avg_pool2d(site,5,1,2)
    diff=shade35(photo)-shade35(nominal)
    reset=shade35(photo)-shade35(next_color)
    tint=(value-nominal.mean(1,keepdim=True))*mark
    alt=(value-next_color.mean(1,keepdim=True))*bottom
    d=(.51*diff.abs().mean(1,keepdim=True)+.49*tint.abs())*mark
    b=(.51*reset.abs().mean(1,keepdim=True)+.49*alt.abs())*bottom
    gap=(d-b)*bottom
    direct=(1.-fg)*site*(1.-blocked)
    evidence=torch.cat([photo*2.-1.,edge,fg,full,blocked,line,reliability,measured*fg,normal,depth,object_mask,
              mark,nominal*mark,diff*mark,tint,choose,gradient,site,local,contrast35(site),direct,
              a1,a2,d,known*site,underneath,rear,separation,next_color*bottom,reset*bottom,alt,agree,gap,b,
              (normal*underneath).sum(1,keepdim=True),direct*(1.-rear)*float(with_back)],1)
    return evidence,site
class Local35(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.sense=nn.Sequential(branch28(channels,24,3),Body28(24))
        self.ctx=nn.Sequential(branch28(24,40,3,2),Body28(40))
        self.deep=nn.Sequential(branch28(40,64,3,2),Body28(64))
        self.top=nn.Sequential(branch28(64,96,3,2),Body28(96),Body28(96))
        self.coarse=nn.Sequential(branch28(160,64,1),Body28(64))
        self.mid=nn.Sequential(branch28(104,48,1),Body28(48))
        self.at=nn.Sequential(branch28(72,32,1),branch28(32,24,3),nn.Conv2d(24,4,1))
        self.vote=nn.Sequential(nn.Linear(288,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,40),nn.SiLU(),nn.Linear(40,1))
    def forward(self,z,site):
        def join(a,b):return torch.cat([F.interpolate(a,scale_factor=2,mode='nearest'),b],1)
        a=self.sense(z);b=self.ctx(a);c=self.deep(b);last=self.top(c)
        small=self.coarse(join(last,c));mid=self.mid(join(small,b))
        point=self.at(join(mid,a))
        focus=F.avg_pool2d(site,8,8)
        maps=last.float()
        flat=torch.cat([maps.mean((2,3)),(maps*focus).sum((2,3))/focus.sum((2,3)).clamp_min(.01),
                         (maps*focus.clamp(.02,1.).sqrt()).amax((2,3))],1)
        score=self.vote(flat)[:,0]
        return score.float(),point.float()
def shape35():
    x=torch.zeros((2,28,48,48),device='cuda',dtype=torch.uint8)
    y=torch.ones(2,device=x.device)
    return input35(x,y,y,True,True)[0].shape[1]
def run35(head,batch,with_back,with_color,training=False):
    v=batch['pixels']
    axes=[]
    if training:
        mask=int(batch.get('turn',0))
        axes=[d for b,d in [(1,3),(2,2)]if mask&b]
        if axes:
            v=v.flip(axes)
            for d in axes:
                t=3-d
                for col in [8,11,19]:
                    v[:,col+t]=255-v[:,col+t]
    z,site=input35(v,batch['box'][:,2],batch['area'].float(),with_back,with_color,training)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        score,field=head(z,site)
    if axes:field=field.flip(axes);site=site.flip(axes)
    return score,field,site
def metric35(score,field,site):
    pix=field.softmax(1)
    candidate=pix[:,1:2]*site
    context=F.avg_pool2d(candidate,3,1,1)/F.avg_pool2d(site,3,1,1).clamp_min(.15)
    key=site*(.62*candidate+.38*context)
    peak,loc=key.flatten(1).max(1)
    prob=score.sigmoid()
    value=prob*(.78+.22*peak)
    mean=candidate.sum((1,2,3))/site.sum((1,2,3)).clamp_min(1.)
    return dict(confidence=value,coord=loc,prob=prob,peak=peak,mean=mean,
        obstruction=(pix[:,2:3]*site).sum((1,2,3))/site.sum((1,2,3)).clamp_min(1.),
        wrong=(pix[:,3:4]*site).sum((1,2,3))/site.sum((1,2,3)).clamp_min(1.))
def penalty35(batch,score,field,site):
    truth=batch['gold'].long()
    target=batch['positive'].float()
    weights=batch['weight'].float()
    useful=truth>0
    change=truth==2
    # Absolute evidence on every projected instance, and relative evidence within each frame.
    a=F.softplus(-score);b=F.softplus(score)
    positive=target*weights
    nominal=(1.-target)*weights
    def avg(x,k):return (x*k).sum()/k.sum().clamp_min(1.)
    focal=.5+.5*(score.sigmoid()-target).abs()
    binary=.83*avg(a*focal,positive)+1.45*avg(b*focal,nominal)
    # Within-image comparison. Padding reuses the first index but is always masked out.
    cand=batch['links'];valid=cand>=0;arr=cand.clip(min=0)
    high=torch.where(valid&(nominal[arr]>.5),score[arr],-30.).amax(1)
    pos=torch.where(valid&(positive[arr]>.0),score[arr],-30.).amax(1)
    ranking=avg(F.softplus(1.45+high-pos),((pos>-29.)&(high>-29.)).float())
    hard=avg(F.softplus(high+.80),((pos<=-29.)&(high>-29.)).float())
    loss=-field.log_softmax(1).gather(1,(truth-1).clamp_min(0)[:,None])[:,0]
    area=site.sum((1,2,3)).clamp_min(1.)
    v=(loss*useful).sum((1,2))/area
    missing=(loss*change).sum((1,2))/change.sum((1,2)).clamp_min(1.)
    supervised=avg(v,weights)+.82*avg(missing,positive)
    cp=field.softmax(1)[:,1]*useful
    overlap=1.-(2.*(cp*change).sum((1,2))+1.)/((cp+change).sum((1,2))+1.)
    dice=avg(overlap,positive)
    parts= [binary,supervised,ranking,hard,dice]
    total=binary+.84*supervised+.28*ranking+.37*hard+.49*dice
    return total,torch.stack([total]+parts).detach()
def block35(data,idx,links=None):
    out={}
    for name in ['pixels','area','number','gold','positive','weight','box']:
        if name not in data:continue
        x=torch.as_tensor(data[name][idx],device='cuda')
        if name=='pixels':x=x.permute(0,3,1,2)
        out[name]=x
    if links is not None:out['links']=torch.as_tensor(links,device='cuda',dtype=torch.long)
    return out
def smoke35():
    deterministic33();seed25(SEED35)
    q=region_after35('extra',1,'color')
    groups=q['lengths'];off=np.r_[0,np.cumsum(groups)[:-1]]
    links=off[:,None]+np.arange(max(groups))
    links=np.where(links<(off+groups)[:,None],links,-1)
    batch=block35(q,slice(None),links)
    net=Local35(shape35()).cuda()
    print('channels',shape35(),'trainable',sum(p.numel()for p in net.parameters()))
    for behind in (False,True):
        net.zero_grad(set_to_none=True)
        args=run35(net,batch,behind,True,True)
        loss,s=penalty35(batch,*args);loss.backward()
        print('layer',behind,'losses',s.cpu().tolist(),'memory',int(torch.cuda.max_memory_allocated()>>20),'MiB',flush=True)
        assert torch.isfinite(s).all()and all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
        if not behind:
            x=run35(net,batch,behind,True)
            b=dict(batch,pixels=batch['pixels'].clone())
            b['pixels'][:,19:27]=255-b['pixels'][:,19:27]
            y=run35(net,b,behind,True)
            assert all(torch.equal(a,c)for a,c in zip(x,y))
if __name__=='__main__':smoke35()
