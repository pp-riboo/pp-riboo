"""A single extension of the 10 RF features and site evidence. All slots share weights, no location numbers as a feature."""
from scopeprep11 import *
from omrevidence10 import nn,masks_for,nn_input,runback,visual_stack,optimizer_groups,batch_select,Evidence
import math
RUN11=FULL/'models'
TYPES11=['uncertain','supported','missing','color','shift','substitute']
def supervise11(q,labs,regions):
    # Training/assessment only. RGB and unmodified model observations are stored separately.
    assert len(q['ids'])==2*len(labs)
    y=np.full(q['ids'].shape,-1,dtype='i8')
    available=q['ids']>0
    y[available]=0
    status=np.zeros(y.shape,dtype=bool)
    display=np.zeros(y.shape,dtype=bool)
    mask=np.zeros((len(y),48,48),'f')
    delta=np.zeros_like(mask)
    active=np.zeros(len(y),bool)
    edited=np.zeros(len(y),bool);encoded=[]
    for i,r in enumerate(labs):
        j=2*i;edited[j+1]=True
        ok=available[j]&(np.array(r['surface'])>=96)
        y[j:j+2,ok]=1
        for a,target in enumerate(r['targets']):
            k=target-1
            assert q['ids'][j,k]==target
            status[j+1,k]=True
            display[j+1,k]=not r['equal'] and r['visible'][a]>0 and r['changed_pixels'][a]>0
            if r['equal']:
                y[j:j+2,k]=0;continue
            if r['visible'][a]<20 or r['changed_pixels'][a]<9:
                y[j+1,k]=0;continue
            active[j+1]=True
            y[j+1,k]=TYPES11.index(r['kind'])
            raw=np.unpackbits(regions[i,a],axis=1)
            assert int(raw.sum())==r['visible'][a]
            mask[j+1]+=cv2.resize(raw.astype('f'),(48,48),interpolation=cv2.INTER_AREA)
        if not r['equal']:
            # Auxiliary displacement/extra-foreground supervision, only from the matched training pair.
            diff=np.abs(q['im'][j].astype('f')-q['im'][j+1]).mean(2)
            delta[j+1]=cv2.resize(np.clip((diff-2)/35.,0.,1.),(48,48),interpolation=cv2.INTER_AREA)
        encoded.extend((r['mode'],r['mode']))
    assert mask.max()<=1.0001
    return dict(y=y,known_change=status,visible=display,learn=active,heat=mask,delta=delta,edited=edited),encoded
def load_table11(split,truth=True,limit=None,device='cuda'):
    if split=='test'and truth:assert (FULL/'predicted.json').exists()
    images=[];sup=[];modes=[];objects=[];regions=[];details=[]
    for i,row in enumerate(scope_catalog()[split][:limit]):
        if truth:
            q,d,t=site_fields11(split,i,True)
            annotations,labels=supervise11(q,d,t)
            sup.append(annotations);modes.extend(labels);regions.append(t);details+=d
        else:q=site_fields11(split,i)
        objects.extend([i]*len(q['im']))
        images.append(q)
    def data(d):
        return {k:torch.as_tensor(np.concatenate([s[k]for s in d]),device=device)for k in d[0]}
    u=data(images)
    if not truth:return u
    return u,data(sup),dict(product=np.int32(objects),modes=np.asarray(modes),regions=np.concatenate(regions),pairs=details)
def group_inputs(d):
    # Limit the 10 comparator to the actual additions and preserve its trained four-site context.
    i=d['ids'];add=d['new']&(i>0)
    assert torch.all(add.sum(1)<=4)
    j=i.masked_fill(~add,500).long().topk(4,dim=1,largest=False).indices
    b=torch.arange(len(i),device=i.device)[:,None]
    hit=add[b,j]
    ids=i[b,j]*hit
    mapping=torch.arange(1,5,device=i.device)[None].expand(len(i),4)
    tab=torch.zeros((len(i),MAXS+1),device=i.device,dtype=torch.long)
    tab[b,j+1]=mapping*hit
    scope=tab[torch.arange(len(i),device=i.device)[:,None,None],d['site'].long()]
    return dict(d,ids=ids,site=scope,obs=d['obs'][b,j]*hit[:,:,None],valid=d['valid'][b,j]&hit,old=d['old'][b,j]*hit,new=hit)
def activated11(z):
    return torch.logsumexp(z[:,:,2:],2)-torch.logsumexp(z[:,:,:2],2)
def eligibility11(d,m):
    s=(m*(1.-d['surface'][:,9:10].float()/255.)).sum((2,3))
    return (d['ids']>0)&d['valid']&d['usable'][:,None]&(s>=.55)
def confidence11(output,d,m):
    raw=activated11(output)
    allow=eligibility11(d,m)
    return raw.masked_fill(~allow,-60.)
def pixel_shift(d,rgb,m):
    # Search nearby offsets for reappearance of the missing material. Use a displaced interval
    # of roughly 8..80 pixels in the original photo. No synthetic camera or true shift is given.
    a=d['surface'].float()/255.
    fg=a[:,8:9];vis=1.-a[:,9:10];render=a[:,1:4]
    def mix(x):
        return .54*x+.46*x/(x.sum(1,keepdim=True)+.12)
    query=mix(rgb);expected=mix(render)
    base=(query-expected).abs().mean(1,keepdim=True)
    change=(vis*(fg-a[:,:1]).abs()+vis*base*fg).clamp(0,1)
    cue=torch.cat([query,fg*vis,change],1)
    result=[]
    # Avoid a 2-D cyclic wrap by padding, keeping pixels without evidence at confidence zero.
    pad=F.pad(cue,(10,10,10,10))
    for k in [1,2,4,7,10]:
        roll=[]
        for x,y in ((k,0),(-k,0),(0,k),(0,-k),(k,k),(k,-k),(-k,k),(-k,-k)):
            a1=pad[:,:,10+y:58+y,10+x:58+x]
            cost=(a1[:,:3]-expected).abs().mean(1,keepdim=True)
            gain=(base-cost).clamp_min(0)*2.+(1-fg)*.55
            strength=(-6.5*cost).exp()*a1[:,3:4]*(.15+.85*a1[:,4:5])*gain
            roll.append(strength)
        v=torch.cat(roll,1)
        area=m.flatten(2)
        pooled=(area@v.flatten(2).transpose(1,2))/area.sum(2,keepdim=True).clamp_min(.1)
        result.extend([pooled.amax(2),pooled.mean(2)])
    return torch.stack(result,2)
class AssemblyEvidence(Evidence):
    def __init__(self):
        super().__init__()
        self.read[-1]=nn.Linear(48,len(TYPES11))
        self.ring=nn.Sequential(nn.Linear(22*2+10+8,72),nn.LayerNorm(72),nn.SiLU(),nn.Dropout(.09),nn.Linear(72,48))
        self.relation=nn.Sequential(nn.Linear(48*3+8,64),nn.SiLU(),nn.Linear(64,48))
        self.delta=nn.Sequential(nn.Conv2d(22,22,3,padding=1),nn.SiLU(),nn.Conv2d(22,1,1))
        self.spatial=nn.Conv2d(22,1,1)
        nn.init.zeros_(self.spatial.weight);nn.init.zeros_(self.spatial.bias)
        self.relation[-1].weight.data.zero_()
        self.relation[-1].bias.data.zero_()
    def initialize(self,head):
        state=self.state_dict()
        for k,v in head.state_dict().items():
            if k in ('read.3.weight','read.3.bias'):
                state[k][:5]=v
                state[k][5]=v[4]
                if k.endswith('bias'):state[k][5]-=.8
            else:state[k]=v
        self.load_state_dict(state)
    def forward(self,d,rgb,features):
        # Transfer the actual selected v10 head before learning new context. All 32 placements
        # interact through each part's image footprint, local neighborhood and a global summary.
        m=masks_for(d)
        a=visual_stack(d,rgb,m)
        features=F.normalize(features.float(),dim=1)*16.
        v=self.region(features)
        if v.shape[-1]!=48:v=F.interpolate(v,48,mode='bilinear',align_corners=False)
        pixel=self.pixel(torch.cat([a,v],1)).float()
        inner=F.max_pool2d(m,3,1,1);middle=F.max_pool2d(m,7,1,3)
        rim=middle-inner
        # 48x48 nearest ring and a second band covering adjacent pieces and displaced studs.
        far=F.max_pool2d(m,13,1,6)-middle
        safe=m*(1.-a[:,12:13])
        def pool(region,x=pixel):
            r=region.flatten(2)
            return (r@x.flatten(2).transpose(1,2)).float()/r.sum(2,keepdim=True).clamp_min(.05)
        shape=self.geometry(((d['obs']-self.mean)/self.sd).clamp(-5,5))
        area=m.sum((2,3));seen=safe.sum((2,3))
        hints=torch.stack([torch.log1p(area),torch.log1p(seen),seen/area.clamp_min(.1),
            m.amax((2,3)),d['old'].clamp(-8,8)/5,d['valid'].float(),
            d['usable'].float()[:,None].expand_as(area),(d['flag']!=0).float()[:,None].expand_as(area)],2)
        inside=pool(m);close=pool(rim)
        vec=torch.cat([inside,pool(safe),close,pool(m*F.avg_pool2d(m,5,1,2)),shape,hints],2)
        h=self.site(vec)
        rings=self.ring(torch.cat([close-inside,pool(far)-inside,pixel_shift(d,rgb,m),hints],2))
        allow=(d['ids']>0).float()[:,:,None]
        r=inner.flatten(2)
        neighbors=(r@m.flatten(2).transpose(1,2)).float()
        diag=torch.eye(m.shape[1],device=m.device)[None]
        neighbors=(neighbors*(1-diag)).clamp_min(0).sqrt()*allow.transpose(1,2)
        neighbors=neighbors/neighbors.sum(2,keepdim=True).clamp_min(1.)
        other=neighbors@h.float()
        h=h+self.relation(torch.cat([h,rings,other,hints],2))
        context=(h*allow).sum(1,keepdim=True)/allow.sum(1,keepdim=True).clamp_min(1.)
        logits=self.read(torch.cat([h,context.expand_as(h)],2)).float()
        return logits,pixel[:,0]+self.spatial(pixel)[:,0].float(),self.delta(pixel)[:,0].float()
def full_init11(tune):
    config=sealed_omr()
    net,head,details=load_evidence(config['selection'])
    torch.manual_seed(PLAN_FULL['seed'])
    model=AssemblyEvidence().cuda();model.initialize(head)
    del head
    groups=optimizer_groups(net,model,tune)
    return net.eval(),model,groups
def call11(net,head,d,train=False):
    z,rgb=nn_input(d,train)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return head(d,rgb,runback(net,z))
def loss11(d,g,out):
    z,p,v=out
    labels=g['y'].long()
    m=masks_for(d);ok=eligibility11(d,m)
    labels=torch.where((labels>=0)&~ok,0,labels)
    # Normalize within each paired image. Penalize the largest false response, not only mean background.
    weights=z.new_tensor([.21,.51,4.8,5.2,6.3,6.3])
    ce=F.cross_entropy(z.flatten(0,1),labels.flatten(),weight=weights,ignore_index=-1)
    signal=activated11(z)
    yes=(labels>=2)
    avoid=ok&~yes&~g['known_change']
    worst=signal.masked_fill(~avoid,-25.).amax(1)
    hard=F.softplus(worst+1.85)
    hit=F.softplus(1.8-signal[yes]).sum()/yes.sum().clamp_min(1)
    selected=yes[1::2]
    match=F.softplus(2.8+signal[::2]-signal[1::2])
    inside_loss=(match*selected).sum()/selected.sum().clamp_min(1)
    gap=F.softplus(1.4+worst[:,None]-signal)
    conflict=(gap*yes).sum()/yes.sum().clamp_min(1)
    def point_loss(v,ref):
        amp=ref.sum((1,2))
        show=(amp>.45)&yes.any(1)
        cost=F.binary_cross_entropy_with_logits(v,ref,reduction='none')
        cost=(cost*(.16+5.*ref)).mean()
        dice=1.-(2*(v.sigmoid()*ref).sum((1,2))+1)/(v.sigmoid().sum((1,2))+amp+1)
        overlap=(dice*show).sum()/show.sum().clamp_min(1)
        return .75*cost+.36*overlap
    return ce+.16*inside_loss+.17*conflict+.13*(hit+hard.mean())+point_loss(p,g['heat'])+.52*point_loss(v,g['delta'])
def check11():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    net,head,params=full_init11(True)
    # One forward/backward only. No checkpoint may be written here.
    path=FULLD/'dev'
    with np.load(path/'000.npz',allow_pickle=False)as f:x=dict(f)
    with np.load(path/'000-targets.npz',allow_pickle=False)as l:
        gt,_=supervise11(x,json.loads(str(l['scenes'])),l['regions'])
    sel=np.r_[0:4,16:20,42:46,52:60]
    x=to_gpu({k:v[sel]for k,v in x.items()});gt=to_gpu({k:v[sel]for k,v in gt.items()})
    y=group_inputs(x)
    assert y['ids'].shape[1]==4 and y['site'].max()<=4
    out=call11(net,head,x,True)
    loss=loss11(x,gt,out)
    loss.backward()
    for group in params:
        assert all(w.grad is not None and torch.isfinite(w.grad).all()for w in group)
    print('full11 smoke',tuple(out[0].shape),float(loss.detach()),[len(a)for a in params],[sum(w.numel()for w in a)for a in params],flush=True)
if __name__=='__main__':check11()
