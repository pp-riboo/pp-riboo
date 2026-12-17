"""One continued RF/DINO model. Compare an RGB image with its registered, unedited CAD using shared visual features."""
from capture12 import *
from scopelock11 import (get_model11,batch_select,supervise11,nn_input,runback,activated11,
                          optimizer_groups,score11,nn,F)
from safetensors.torch import load_file,save_file
import torch
HEAD12=HOME12/'weights'
def example12(d,annotations,regions):
    # Do not put references to changed parts into d. These tensors are training-only supervision or post-lock metrics.
    y,modes=supervise11(d,annotations,regions)
    wide=np.zeros((len(d['ids']),192,192),'u1')
    for j,r in enumerate(annotations):
        i=j*2+1
        for z,t in enumerate(r['targets']):
            if y['y'][i,t-1]<2:continue
            raw=np.unpackbits(regions[j,z],axis=1).reshape(192,2,192,2)
            wide[i]+=raw.sum((1,3)).astype('u1')
    assert wide.max()<=4
    y['wide']=wide
    return y,modes
def norm12(q):
    up=F.interpolate(q,384,mode='bilinear',align_corners=False)
    return ((up-up.new_tensor([.485,.456,.406])[None,:,None,None])/up.new_tensor([.229,.224,.225])[None,:,None,None]).contiguous()
def edge12(t):
    pad=F.pad(t,(1,1,1,1),mode='replicate')
    a=(pad[:,:,1:-1,2:]-pad[:,:,1:-1,:-2]).abs().amax(1,keepdim=True)
    b=(pad[:,:,2:,1:-1]-pad[:,:,:-2,1:-1]).abs().amax(1,keepdim=True)
    return torch.cat([a,b],1)
def prep12(d,train=False):
    # Background of the CAD is flat. No normal photograph of this product is assumed.
    rgb=d['im'].float().permute(0,3,1,2)/255.
    ref=d['ref'].float().permute(0,3,1,2)/255.
    valid=(d['hi']>0)[:,None]
    background=ref.new_full((len(ref),3,1,1),.55)
    if train:
        # Pair-matched mild geometric-preserving photometric augmentation.
        rand=lambda c:torch.rand(len(rgb)//2,c,1,1,device='cuda').repeat_interleave(2,0)
        rgb=(rgb*(.90+.18*rand(1))*(.95+.11*rand(3))+.048*rand(1)-.016).clamp(0,1)
        rgb=torch.lerp(rgb,F.avg_pool2d(rgb,3,1,1),rand(1)*.37)
        background=.39+.32*rand(1)
    target=torch.where(valid,ref,background)
    return rgb,ref,target
def twin12(net,rgb,normal):
    # One shared set of RF-DETR parameters for both branches.
    return runback(net,norm12(torch.cat([rgb,normal],0))).chunk(2)
def normalize12(a):
    return a/(a.sum(1,keepdim=True)+.13)
def masks12(d):
    ids=d['hi']
    v=torch.arange(1,d['ids'].shape[1]+1,device=ids.device)[None,:,None,None]
    return F.avg_pool2d((ids[:,None]==v).float(),2)
def valid12(d,mask,occ):
    traffic=mask*(1.-occ)
    area=mask.sum((2,3))
    seen=traffic.sum((2,3))
    ok=(d['ids']>0)&d['usable'][:,None]&(seen>=1.15)
    return ok,area,seen,traffic
def spatial12(d,rgb,ref,p,delta):
    shape=F.avg_pool2d((d['hi']>0).float()[:,None],2)
    fg=d['fg'][:,None].float()/255.
    cover=F.interpolate(d['surface'][:,9:10].float()/255.,96,mode='bilinear',align_corners=False)
    known=d['rgb_known'][:,None,None,None].float()
    q=F.avg_pool2d(rgb,2);r=F.avg_pool2d(ref,2)
    e=edge12(q);f=edge12(r)
    refdiff=(r-q).abs()*known
    huediff=(normalize12(q)-normalize12(r)).abs()*known
    low=torch.cat([p[:,None].clamp(-7,7)/6,delta[:,None].sigmoid(),
        d['field'][:,:1].float().clamp(-7.,7.)/6,d['field'][:,1:].float().clamp(-2,2),
        d['surface'][:,4:8].float()/255.],1)
    up=F.interpolate(low,96,mode='bilinear',align_corners=False)
    # 3+3+3+3+1+1+1+1+1+2+2+2+2+2+8 = 35
    signal=torch.cat([q,r,refdiff,huediff,shape,fg,fg-shape,cover,known.expand_as(fg),
        e,f,(f-e).abs(),F.relu(f-F.max_pool2d(e,5,1,2)),F.relu(e-F.max_pool2d(f,5,1,2)),up],1)
    return signal,cover
class Precise12(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.region=nn.Sequential(nn.Conv2d(256,56,1,bias=False),nn.GroupNorm(8,56),nn.SiLU(),
            nn.Conv2d(56,8*9,3,padding=1),nn.PixelShuffle(3))
        self.fuse=nn.Sequential(nn.Conv2d(35+8*3+3,48,3,padding=1,bias=False),nn.GroupNorm(8,48),nn.SiLU(),
            nn.Conv2d(48,36,3,padding=1,bias=False),nn.GroupNorm(6,36),nn.SiLU(),
            nn.Conv2d(36,26,3,padding=1),nn.SiLU())
        self.localize=nn.Sequential(nn.Conv2d(26,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,4,1),nn.PixelShuffle(2))
        self.delta_mask=nn.Conv2d(26,1,1)
        self.read=nn.Sequential(nn.Linear(26*6+19,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.09),
            nn.Linear(128,72),nn.SiLU(),nn.Linear(72,5))
        self.read[-1].weight.data.mul_(.1);self.read[-1].bias.data.zero_()
    def forward(self,d,rgb,ref,u,v):
        # Inherit the exact 11 representation, including uncertainty for masked or unobserved parts.
        z,p,delta=self.base(d,F.avg_pool2d(rgb,4),u)
        inputs,occ=spatial12(d,rgb,ref,p,delta)
        masks=masks12(d)
        allow,area,support,seen=valid12(d,masks,occ)
        a=F.normalize(u.float(),dim=1)
        b=F.normalize(v.float(),dim=1)
        r,s=self.region(torch.cat([a,b],0)*16.).chunk(2)
        t=torch.cat([r,s,(r-s).abs()],1)
        local=(r-s).float().abs().mean(1,keepdim=True)
        minimum=-F.max_pool2d(-local,3,1,1)
        sim=F.interpolate((a*b).sum(1,keepdim=True),local.shape[-2:],mode='bilinear',align_corners=False)
        x=F.interpolate(torch.cat([t,local,minimum,sim],1),96,mode='bilinear',align_corners=False)
        h=self.fuse(torch.cat([inputs,x],1)).float()
        heat=self.localize(h).float()[:,0]
        dmask=self.delta_mask(h).float()[:,0]
        mnear=F.max_pool2d(masks,5,1,2)
        halo=F.max_pool2d(masks,13,1,6)
        active=seen*(.19+F.avg_pool2d(masks,5,1,2))
        response=F.avg_pool2d(heat.sigmoid()[:,None],2)
        stable=seen*(response+.02).detach()
        context=seen*F.max_pool2d(dmask[:,None].sigmoid().detach(),7,1,3)
        # Average and context evidence over the expected installation, its interior, and two disjoint rings.
        def pool(a):
            w=a.flatten(2)
            return (w@h.flatten(2).transpose(1,2)).float()/w.sum(2,keepdim=True).clamp_min(.035)
        means=pool(seen)
        loc=[means,pool(active),pool(stable),pool(context),pool(mnear-masks)-means,pool(halo-mnear)-means]
        conf=activated11(z).clamp(-8.,8.)
        cg=conf-(conf*allow).sum(1,keepdim=True)/allow.sum(1,keepdim=True).clamp_min(1)
        ent=d['edge_summary'].float()
        vec=torch.stack([area.log1p(),support.log1p(),support/area.clamp_min(1.),masks.amax((2,3)),conf/5,cg/5,
             d['old'].clamp(-9.,9.)/5,d['valid'].float(),d['rgb_known'].float()[:,None].expand_as(area),
             d['quality'][:,0:1].expand_as(area).float(),ent[:,-1,:1].expand_as(area),ent[:,:,2].sum(1,keepdim=True).expand_as(area)/3.,
             (response*seen).sum((2,3))/support.clamp_min(1)],2)
        high=self.read(torch.cat([*loc,vec,z.clamp(-9.,9.)/6],2)).float()
        known=d['rgb_known'][:,None].float()
        alarm=high[:,:,0]+(.36+.43*known)*conf-1.2*(1.-known)
        typ=high[:,:,1:]+.38*z[:,:,2:].clamp(-10,10)
        # A textureless reference cannot establish a wrong palette.
        typ=typ.masked_fill((known[:,:,None]==0)&(torch.arange(4,device=z.device)==1),-12.)
        return dict(alarm=alarm,type=typ,allow=allow,heat=heat,delta=dmask,base=z,prior=p,area=area,support=support)
def forward12(net,head,d,train=False,encoded=None):
    rgb,ref,normal=prep12(d,train)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a,b=twin12(net,rgb,normal)if encoded is None else encoded
        return head(d,rgb,ref,a,b)
def init12():
    parent=verify_scope11()['selected']
    net,base,_=get_model11(parent)
    torch.manual_seed(PLAN12['seed'])
    module=Precise12(base).cuda()
    net.eval();module.eval()
    return net,module
def trainable12(net,head,tune):
    _,*other=optimizer_groups(net,head,tune)
    skip=list(head.base.parameters())
    head.base.requires_grad_(tune)
    extra=[v for k,v in head.named_parameters()if not k.startswith('base.')]
    return [extra,skip,*other]if tune else [extra]
def loss12(d,y,out):
    score=out['alarm']
    typ=out['type']
    truth=y['y'];visible=out['allow']
    yes=(truth>=2)&visible
    no=(truth>=0)&~y['known_change']&visible
    hard=score.masked_fill(~no,-32.).amax(1)
    # Hard negative and within-image ranking, a normal/edited comparison and an explicit conditional cause.
    W=torch.where(d['rgb_known'][:,None],1.,.83)
    W=W*(1.+.58*(out['area']<22.).float()+.25*(truth>2).float())
    pos=F.softplus(2.0-score)
    posloss=(W*yes*pos).sum()/(yes*W).sum().clamp_min(1)
    neg=(F.softplus(score+1.9)*no).sum()/no.sum().clamp_min(1)
    per_photo=F.softplus(hard+1.72).mean()
    conflict=(F.softplus(hard[:,None]+2.2-score)*yes).sum()/yes.sum().clamp_min(1)
    pair=F.softplus(3.25+score[::2]-score[1::2])
    pair=(pair*yes[1::2]).sum()/yes.sum().clamp_min(1)
    weights=score.new_tensor([.48,1.1,2.35,2.9])
    types=F.cross_entropy(typ.flatten(0,1),(truth-2).clip(min=0).flatten(),weight=weights,reduction='none').view_as(score)
    diagnostic=(types*yes).sum()/(weights[(truth-2).clip(min=0)]*yes).sum().clamp_min(1.)
    target=y['wide'].float()*.25
    def pixel(v,t):
        area=t.sum((1,2));prob=v.sigmoid()
        index=area>.45
        bce=F.binary_cross_entropy_with_logits(v,t,reduction='none')
        fg=(bce*t).sum((1,2))/area.clamp_min(.25)
        dice=1.-(2*(prob*t).sum((1,2))+1.)/(prob.sum((1,2))+area+1.)
        bg=(bce*(1-t)).mean()
        return ((.19*fg+.73*dice)*index).sum()/index.sum().clamp_min(1.)+bg*.52
    heat=pixel(out['heat'],target)
    delta=pixel(out['delta'],F.interpolate(y['delta'][:,None],96,mode='bilinear',align_corners=False)[:,0])
    return .33*posloss+.26*per_photo+.12*neg+.13*conflict+.17*pair+.55*diagnostic+.75*heat+.36*delta
def smoke12():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    d,labs,masks=item12('dev',0,True)
    gt,_=example12(d,labs,masks)
    pick=np.r_[0:2,12:14,26:28,40:42,46:48,52:54,58:60,68:72,84:86]
    data=to_gpu({k:v[pick]for k,v in d.items()})
    targets=to_gpu({k:v[pick]for k,v in gt.items()})
    net,h=init12()
    for tune in (False,True):
        params=trainable12(net,h,tune)
        h.train();h.base.train(tune);out=forward12(net,h,data,True)
        loss=loss12(data,targets,out)
        loss.backward()
        ok=all(w.grad is not None and torch.isfinite(w.grad).all()for group in params for w in group)
        print('smoke12',tune,ok,[len(q)for q in params],[sum(v.numel()for v in q)for q in params],
            'loss',round(loss.item(),4),'grid',tuple(out['heat'].shape),flush=True)
        assert ok
        net.zero_grad(set_to_none=True);h.zero_grad(set_to_none=True)
if __name__=='__main__':smoke12()
