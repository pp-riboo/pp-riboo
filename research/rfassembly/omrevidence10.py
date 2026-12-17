"""RF-DETR features conditioned on where the instruction says each part belongs."""
from omrprep10 import *
from rf09 import runback
import torch.nn as nn
from safetensors.torch import load_file,save_file
TYPES=('insufficient','supported','omission','pigment','shift')
MISSING={'clear','crop','partial'}
def to_gpu(d):return {k:torch.as_tensor(v,device='cuda')for k,v in d.items()}
def annotate(masks,metadata,ids):
    # Labels are consumed only for fitting or scoring. The geometry of the visible target is never a feature.
    count=len(ids);assert count==len(metadata)*2
    slot=np.full(ids.shape,-1,'i');valid=ids>0
    truth=np.full(count,-1,'i')
    changed=np.zeros(count,bool)
    target=np.zeros(count,'i')
    exists=np.zeros(count,bool)
    available=np.zeros(count,bool)
    mode=[];label=[]
    map0=np.zeros((count,48,48),'f')
    for j,t in enumerate(metadata):
        old=2*j;edited=old+1
        add=ids[old,valid[old]]
        assert len(t['step_pixels'])==len(add)
        assert np.array_equal(add,ids[edited,valid[edited]])
        candidate=np.flatnonzero(add==t['target'])
        inside=t['mode']!='prior'
        assert (len(candidate)==1)==inside
        vis=np.int32(t['step_pixels'])
        is_visible=(vis>=128)
        for index in [old,edited]:
            slot[index,valid[index]]=is_visible.astype('i')
            if inside:truth[index]=candidate[0]
            exists[index]=bool(is_visible.all() and len(is_visible))
            available[index]=bool(not t['equal'] and t['visible']>0)
            target[index]=t['target']
            label.append(t);mode.append(t['mode'])
        changed[edited]=True
        if not inside:continue
        q=truth[edited]
        if t['equal']or t['visible']<24:
            slot[edited,q]=0
            if t['equal']:slot[old,q]=0
            continue
        tag=t['mode']
        slot[edited,q]=2 if tag in MISSING else 3 if tag=='pigment'else 4
        map0[edited]=cv2.resize(np.float32(masks[j]),(48,48),interpolation=cv2.INTER_AREA)
    return dict(y=slot,edited=changed,index=truth,target=target,has_pixels=available,all_visible=exists,heat=map0),mode,label
def batch_select(x,i):
    return {k:m[i]for k,m in x.items()}
def table(split,training=True):
    assert split in ('train','dev')or (split=='test'and (not training or (SCORE/'predictions.json').is_file()))
    x=[];gt=[];modes=[];meta=[];baseline=[];codes=[];masks=[]
    for i,entry in enumerate(manifest(split)):
        if training:
            d,info,obj,t=get_fields(split,i,True)
            desc,kind,row=annotate(t,obj,d['ids'])
            gt.append(desc);modes.extend(kind);meta.extend(row)
            masks.append(np.packbits(t,axis=2))
        else:d,info=get_fields(split,i,False)
        x.append(d);baseline.append(info['baseline']);codes.extend([i]*info['n'])
    def cat(items):return {k:np.concatenate([a[k]for a in items])for k in items[0]}
    data=to_gpu(cat(x))
    if not training:return data
    return data,to_gpu(cat(gt)),dict(baseline=baseline,product=np.int32(codes),mode=np.array(modes),meta=meta,truth=np.concatenate(masks))
def nn_input(x,train=False):
    # Pose and raw colors have been captured from full 384×384. No ground truth mask enters this function.
    rgb=x['im'].float().permute(0,3,1,2)/255.
    n=len(rgb)
    if train:
        def u(c):return torch.rand(n,c,1,1,device='cuda')
        rgb=rgb*(.88+.22*u(1))*(.94+.12*u(3))+u(1)*.06-.03
        rgb=torch.lerp(rgb,F.avg_pool2d(rgb,3,1,1),u(1)*.48).clamp(0,1)
    obs=F.avg_pool2d(rgb,4)
    raw=F.interpolate(rgb,384,mode='bilinear',align_corners=False)
    scaled=(raw-raw.new_tensor([.485,.456,.406])[None,:,None,None])/raw.new_tensor([.229,.224,.225])[None,:,None,None]
    return scaled.contiguous(),obs
def masks_for(x):
    structure=x['site']
    site=torch.arange(x['ids'].shape[1],device='cuda')+1
    return F.avg_pool2d((structure[:,None]==site[None,:,None,None]).float(),2)
def visual_stack(x,rgb,m):
    layers=x['surface'].float()/255.
    prior=x['field'].float()
    t=layers[:,1:4];back=layers[:,5:8]
    def hue(a):
        return a/(a.sum(1,keepdim=True)+.12)
    # Explicitly compare how well both front and revealed surfaces explain the observed color.
    comparisons=[(t-rgb).abs(),(back-rgb).abs(),(hue(t)-hue(rgb)).abs(),(hue(back)-hue(rgb)).abs()]
    colors=torch.cat([rgb,layers,*comparisons,prior[:,:1]/8,prior[:,1:2],m.sum(1,keepdim=True)],1)
    assert colors.shape[1]==28
    return colors
class Evidence(nn.Module):
    def __init__(self,dim=279):
        super().__init__()
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('sd',torch.ones(dim))
        self.region=nn.Sequential(nn.Conv2d(256,48,1),nn.GroupNorm(6,48),nn.SiLU(),
               nn.Conv2d(48,9*12,3,padding=1),nn.PixelShuffle(3))
        self.pixel=nn.Sequential(nn.Conv2d(40,48,3,padding=1),nn.GroupNorm(6,48),nn.SiLU(),
               nn.Conv2d(48,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,22,1))
        self.geometry=nn.Sequential(nn.Linear(dim,80),nn.LayerNorm(80),nn.SiLU(),nn.Dropout(.1),nn.Linear(80,40),nn.SiLU())
        self.site=nn.Sequential(nn.Linear(22*4+40+8,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,48),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Dropout(.08),nn.Linear(48,len(TYPES)))
    @torch.no_grad()
    def estimate(self,d):
        ok=d['valid']&(d['ids']>0)
        values=d['obs'][ok]
        self.mean.copy_(values.mean(0));self.sd.copy_(values.std(0).clamp_min(.02))
    def forward(self,x,rgb,features):
        m=masks_for(x);a=visual_stack(x,rgb,m)
        v=self.region(F.normalize(features.float(),dim=1)*16)
        if v.shape[-1]!=48:v=F.interpolate(v,48,mode='bilinear',align_corners=False)
        pixel=self.pixel(torch.cat([a,v],1)).float()
        bound=F.max_pool2d(m,3,1,1)
        rim=F.max_pool2d(m,7,1,3)-bound
        safe=m*(1.-a[:,12:13])
        def pooling(region):
            r=region.flatten(2)
            return (r@pixel.flatten(2).transpose(1,2)).float()/r.sum(2,keepdim=True).clamp_min(.05)
        # Include local distribution and competing nearby slots. Candidate order and part number never enter.
        shape=self.geometry(((x['obs']-self.mean)/self.sd).clamp(-5,5))
        area=m.sum((2,3));seen=safe.sum((2,3))
        hints=torch.stack([torch.log1p(area),torch.log1p(seen),seen/area.clamp_min(.1),
            m.amax((2,3)),x['old'].clamp(-8,8)/5,x['valid'].float(),
            x['usable'].float()[:,None].expand_as(area),(x['flag']!=0).float()[:,None].expand_as(area)],2)
        vec=torch.cat([pooling(m),pooling(safe),pooling(rim),pooling(m*F.avg_pool2d(m,5,1,2)),shape,hints],2)
        h=self.site(vec)
        allow=(x['ids']>0).float()[:,:,None]
        context=(h*allow).sum(1,keepdim=True)/allow.sum(1,keepdim=True).clamp_min(1)
        logits=self.read(torch.cat([h,context.expand_as(h)],2)).float()
        return logits,pixel[:,0]
def feed(net,head,d,train=False):
    z,rgb=nn_input(d,train)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return head(d,rgb,runback(net,z))
def objective(x,gt,output):
    z,p=output
    y=gt['y'].long()
    # Changes at uncertain or badly registered sites must not be treated as proof of presence.
    unusable=~x['usable'][:,None]|~x['valid']
    y=torch.where((y>=0)&unusable,0,y)
    weight=z.new_tensor([.86,1.,1.9,1.7,1.55])
    site=F.cross_entropy(z.flatten(0,1),y.flatten(),weight=weight,ignore_index=-1)
    target=gt['heat'];count=target.sum((1,2))
    valid=((y>=2).any(1))&(count>.5)
    point=F.binary_cross_entropy_with_logits(p,target,reduction='none')
    heat=(point*(.23+6.*target)).mean()
    inside=(p.sigmoid()*target).sum((1,2))
    dice=1.-(2*inside+1)/(p.sigmoid().sum((1,2))+count+1)
    changed=1.*valid
    dice=(dice*changed).sum()/changed.sum().clamp_min(1.)
    values=torch.logsumexp(z[:,:,2:],2)-torch.logsumexp(z[:,:,:2],2)
    n=len(values)//2
    assert len(values)==2*n
    idx=gt['index'][1::2].clamp_min(0).long()
    sel=values.gather(1,idx[:,None].repeat_interleave(2,dim=0)).squeeze(1)
    keep=changed[1::2]
    gap=F.softplus(1.7+sel[0::2]-sel[1::2])
    rank=(gap*keep).sum()/keep.sum().clamp_min(1.)
    return site+.33*rank+.38*dice+.7*heat
def optimizer_groups(net,head,tune):
    net.requires_grad_(False)
    dino=[];project=[]
    for k,w in net.named_parameters():
        if not k.startswith('backbone.'):continue
        if k.startswith('backbone.0.encoder.'):
            if not(any('.layer.'+str(i)+'.' in k for i in [9,10,11])or '.layernorm.'in k):continue
            dino.append(w)
        else:project.append(w)
        w.requires_grad_(tune)
    assert sum(w.numel()for w in dino)==5326464 and len(dino)==56
    return [list(head.parameters()),dino,project] if tune else [list(head.parameters())]
def fresh(seed=122801):
    net,_=load9()
    torch.manual_seed(seed)
    return net.eval(),Evidence().cuda()
def smoke():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    assert not (SCORE/'locked.json').exists()
    net,head=fresh()
    # Only a software forward/backward check. No weights persisted.
    for mode in (False,True):
        v,inf,real,m=get_fields('dev',0,True)
        x=to_gpu({k:a[:8]for k,a in v.items()})
        l=to_gpu({k:a[:8]for k,a in annotate(m,real,v['ids'])[0].items()})
        groups=optimizer_groups(net,head,mode)
        head.train();z,p=feed(net,head,x,False)
        assert z.shape==(8,4,5) and p.shape==(8,48,48)and torch.isfinite(z).all()
        print('forward checked',mode,z.shape,p.shape,'parameters',[sum(w.numel()for w in g)for g in groups],flush=True)
if __name__=='__main__':smoke()
