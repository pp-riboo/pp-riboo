"""An auxiliary dense readout on the *same* chosen RF-DETR with its internal DINOv2. No new external backbone."""
from surface28 import *
from advance26 import *
from distance20 import runback
@lru_cache(8)
def plane28(size):
    v=(torch.arange(size,device='cuda')+.5)*2/size-1
    return torch.stack(torch.meshgrid(v,v,indexing='ij')[::-1],-1)
def unit28(a):return F.normalize(a.float(),dim=1,eps=1.e-5)
def branch28(u,v,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(u,v,k,stride,k//2,bias=False),nn.GroupNorm(8,v),nn.SiLU(inplace=False))
class Body28(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.op=nn.Sequential(branch28(d,d),nn.Conv2d(d,d,3,1,1,bias=False),nn.GroupNorm(8,d))
    def forward(self,z):return F.silu(self.op(z)+z)
class Surface28(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Sequential(branch28(1024,144,1),Body28(144),Body28(144))
        self.tokens=nn.Sequential(nn.Conv2d(144,432,1),nn.PixelShuffle(3),nn.GroupNorm(8,48),nn.SiLU())
        self.pixels=nn.Sequential(branch28(3,24,5,2),branch28(24,40,3,2),Body28(40))
        self.connect=nn.Sequential(branch28(88,64),Body28(64),Body28(64))
        self.out=nn.Sequential(nn.Conv2d(64,32,1),nn.PixelShuffle(2))
    def forward(self,x,stack):
        z=self.tokens(self.input(stack))
        g=self.pixels(x)
        return self.out(self.connect(torch.cat([z,g],1))).float()
def standard28(x):
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
@torch.no_grad()
def blocks28(net,x):
    pieces={}
    def take(m,i,o):
        pieces['mid']=o[1];pieces['last']=o[-1]
    hook=net.backbone[0].encoder.register_forward_hook(take)
    try:proj=runback(net,x)
    finally:hook.remove()
    vals=[proj,pieces['last'],pieces['mid']]
    y=torch.cat([unit28(t)*math.sqrt(t.size(1))for t in vals],dim=1)
    assert y.shape[1:]==(1024,32,32)
    return y
def dense28(net,head,im):
    x=standard28(im)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        stack=blocks28(net,x)
        z=head(x,stack)
    assert z.shape[1:]==(8,192,192)
    # Per pixel foreground, pre-overlay foreground, foreign cover, 3D directions, contour and angular reliability.
    return dict(visible=z[:,0:1],entire=z[:,1:2],cover=z[:,2:3],normal=unit28(torch.cat([z[:,3:5],F.softplus(z[:,5:6])],1)),
        line=z[:,6:7],quality=z[:,7:8])
def to_gpu28(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cuda').permute(0,3,1,2).contiguous().float()
def region28(m):
    # During training only, use the current target to distribute augmentations, never a test annotation.
    t=plane28(m.shape[2])[None]
    good=m[:,0,:,:,None]>.25
    lo=torch.where(good,t,1.).amin((1,2))
    hi=torch.where(good,t,-1.).amax((1,2))
    return (hi+lo)*.5,((hi-lo)*.5).clip(.05,1.)
def make_covers28(m,s):
    n=len(m)
    center,r=region28(m)
    # A rotated card. On real views the only simulated absence is external cover.
    mid=center+(s[0:2].T*2.-1.)*r*.85
    t=plane28(m.shape[-1])[None]-mid[:,None,None]
    a=(s[2]*math.tau).view(-1,1,1)
    x,y=t.unbind(-1)
    u=x*a.cos()+y*a.sin();v=y*a.cos()-x*a.sin()
    wide=(r.amax(1)*(.16+.76*s[3])).view(-1,1,1)
    slim=(r.amin(1)*(.075+.34*s[4])).view(-1,1,1)
    near=(u.abs()<wide)&(v.abs()<slim)
    oval=(u/wide).square()+(v/slim).square()<1
    block=torch.where(s[5,:,None,None]<.42,oval,near)
    area=(block[:,None]*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
    keep=(area>.02)&(area<.47)&(s[6]<.54)
    return (block&keep[:,None,None])[:,None]
def transfer28(d,aug=False,held_cover=False):
    n=len(d);b=to_gpu28(d)
    rng=torch.rand((32,n),device='cuda')
    col=b[:,:3]/255.
    fg=b[:,3:4]/255.;full=b[:,4:5]/255.
    nr=b[:,5:8];valid=(nr[:,0:1]>0).float()
    nr=unit28((nr-127.)*valid)
    edge=b[:,8:9]/255.
    fields=torch.cat([col,fg,full,nr,edge,valid],1)
    if aug:
        # All transformations apply to real and synthetic images before the loss, including the normal directions.
        center,r=region28(full)
        angle=(rng[0]-.5)*math.tau
        u,v=angle.cos(),angle.sin()
        flip=torch.where(rng[1]>.5,1.,-1.)
        turn=torch.stack((flip*u,-flip*v,v,u),1).view(-1,2,2)
        raw_scale=.9+rng[2]*.36
        close=(r.amax(1)*(.95+1.55*rng[3])).clip(.14,1.18)
        zoom=rng[4]<.46
        offset=torch.where(zoom[:,None],center+(rng[5:7].T-.5)*r*.32,center*(.86+.25*rng[7:8].T)+(rng[8:10].T-.5)*.15)
        scale=torch.where(zoom,close,raw_scale)
        M=torch.cat([turn*scale[:,None,None],offset[:,:,None]],2)
        keep=(rng[10]>.17)
        native=torch.eye(2,3,device='cuda')[None]
        transform=torch.where(keep[:,None,None],M,native)
        pos=F.affine_grid(transform,fields.shape,align_corners=False)
        fields=F.grid_sample(fields,pos,padding_mode='zeros',align_corners=False)
        rot=torch.where(keep[:,None,None],turn,native[:,:,:2]).transpose(-1,-2)
        fields[:,5:7]=torch.bmm(rot,fields[:,5:7].flatten(2)).view(n,2,384,384)
    rgb,visible,full,normal,edge,valid=fields.split([3,1,1,3,1,1],1)
    if aug or held_cover:
        card=make_covers28(visible,rng[11:18])
        tone=.08+.8*rng[18:21].T[:,:,None,None]
        rgb=torch.where(card,tone,rgb)
        visible=visible*(~card)
        valid=valid*(~card);edge=edge*(~card)
    if aug:
        # Random lighting without a global frame code. No two appearances share the same transform.
        alpha=.78+.46*rng[21:22].T[:,:,None,None]
        tint=.9+.2*rng[22:25].T[:,:,None,None]
        shift=(rng[25:26].T[:,:,None,None]-.5)*.18
        mu=rgb.mean(1,keepdim=True)
        rgb=mu+(.45+rng[26:27].T[:,:,None,None])*(rgb-mu)
        low=F.avg_pool2d(rgb,5,1,2,count_include_pad=False)
        rgb=rgb+(rgb-low)*(rng[27:28].T[:,:,None,None]-.61)
        tone=F.interpolate(torch.randn([n,1,5,5],device='cuda'),384,mode='bilinear',align_corners=False)*.044
        rgb=((rgb+tone)*alpha*tint+shift+torch.randn_like(rgb)*.012).clamp(0.,1.)
    def pool(x):return F.avg_pool2d(x,2)
    nvec=pool(normal*valid)
    weight=nvec.norm(dim=1,keepdim=True).clamp(0.,1.)
    return rgb,dict(visible=pool(visible),entire=pool(full),cover=pool(full-visible).clamp(0.,1.),
            normal=unit28(nvec),weight=weight,line=F.max_pool2d(edge,2))
def mean28(loss,w):
    return ((loss*w).sum((1,2,3))/w.sum((1,2,3)).clamp_min(1.)).mean()
def dice28(logits,truth):
    f=logits.sigmoid()
    return (1.-(2.*(f*truth).sum((1,2,3))+1.)/((f+truth).sum((1,2,3))+1.)).mean()
def confidence28(out,tgt,w):
    a=(out.sigmoid()-tgt).abs().detach()
    raw=F.binary_cross_entropy_with_logits(out,tgt,reduction='none')
    return mean28(raw*(.25+a*1.75),w)
def objective28(p,g):
    cover=g['cover'];full=g['entire']
    important=full+.15
    def silhouette(k):
        return dice28(p[k],g[k])+.8*confidence28(p[k],g[k],.28+g[k])
    a=silhouette('visible')
    b=silhouette('entire')
    h=confidence28(p['cover'],cover,important+.22+cover*6.)
    ignore_cover=p['cover'].sigmoid()
    consistency=mean28((p['visible'].sigmoid()+ignore_cover-p['entire'].sigmoid()).abs(),important)
    signed=(p['normal']*g['normal']).sum(1,keepdim=True).clip(-1,1)
    w=g['weight']
    cutoff=((signed.detach()-.55)/.42).clip(0.,1.)
    normal=mean28(1.-signed,w)
    quality=mean28(F.binary_cross_entropy_with_logits(p['quality'],cutoff,reduction='none'),w)
    edge=confidence28(p['line'],g['line'],important+.2+g['line']*3.)+.38*dice28(p['line'],g['line'])
    total=a+.74*b+.94*h+.24*consistency+1.65*normal+.16*quality+.54*edge
    stats=torch.stack([total,a,b,h,consistency,normal,quality,edge]).detach()
    return total,stats
def score_map28(p,g):
    def iou(k):
        a=p[k].sigmoid()>.5;b=g[k]>.5
        count=(a|b).sum((1,2,3))
        return (a&b).sum((1,2,3))/count.clamp_min(1)
    align=(g['normal']*p['normal']).sum(1,keepdim=True).clip(-1.,1.)
    use=g['weight']>.66
    def metric(x,mask):return (mask*x).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
    region=g['entire']>.5
    pred=(p['cover']>0)
    false=metric(pred,g['visible']>.5)
    true=metric(pred,g['cover']>.5)
    return dict(visible=iou('visible'),shape=iou('entire'),normal=metric(align,use),under30=metric(align>.8660254,use),
       line=iou('line'),false_covered=false,cover_recall=true,has_cover=(g['cover']>.5).sum((1,2,3))>20,
       area=g['visible'].sum((1,2,3)))
