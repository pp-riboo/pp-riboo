"""Render-vs-observation pose ranking within one image. No IDs, training views, or answers as predictors."""
from sensor18 import *
from omrevidence10 import optimizer_groups
import torch.nn.functional as fun18
from safetensors.torch import load_file,save_file
from torch import nn
FITTED18=S18/'rank'
def teacher_stack18(split):
    d=read09(RAY18/(split+'.json'))
    assert d['rule']==sha09(RAY18/'rule.json')and d['source']==sha09(TEACH18/(split+'.json'))
    assert read09(RAY18/'rule.json')==rule18()and read09(TEACH18/'design.json')==modelspec18()
    return d
def stack18(split):
    s=teacher_stack18(split)
    totals=read09(TEACH18/(split+'.json'))
    n=totals['rows'];aux=[];pack={};offset=0
    for i in range(len(entities15(split))):
        p=content18(split,i)
        t=teacher18(split,i)
        assert s['labels'][i]==sha09(scorepath18(split,i).with_suffix('.json'))
        count=len(p['fit'])
        if i==0:
            pack={k:torch.empty((n,*a.shape[1:]),device='cpu',dtype=torch.from_numpy(a).dtype)for k,a in p.items()}
        for k,x in p.items():pack[k][offset:offset+count].copy_(torch.from_numpy(x))
        aux.append(t);offset+=count
    assert offset==n
    return pack,joined18(aux)
def select18(data,index,online):
    keys=['scene','pose','fit','mask','surface','paint','rgb'if online else 'token']
    return {k:data[k].index_select(0,index).to('cuda',non_blocking=True)for k in keys}
def crop_stack18(x,g):
    # Grid is B,Candidates,H,W,2. Share source features instead of duplicating the full image per camera.
    b,n,s,t,_=g.shape
    a=F.grid_sample(x.float(),g.reshape(b,n*s,t,2),mode='bilinear',padding_mode='zeros',align_corners=False)
    return a.view(b,-1,n,s,t).transpose(1,2).reshape(b*n,-1,s,t)
def stats18(obs,mask,group):
    # Soft agreement over the whole scene plus consistency across distinct proposed viewpoints.
    s=obs[:,[0,5,6,7]].reshape(len(obs),4,-1)
    m=mask.flatten(2)
    inter=m@s.transpose(1,2)
    overlap=inter/(m.sum(2,keepdim=True)+s.sum(2)[:,None]-inter).clamp_min(1.)
    union=m.sum(2)
    n=m@m.transpose(1,2)
    pair=n/(union[:,:,None]+union[:,None]-n).clamp_min(1.)
    rot=rotation(group.reshape(-1,6)).reshape(*group.shape[:2],9)
    cosine=((rot@rot.transpose(1,2)-1)*.5).clamp(-1.,1.)
    eye=torch.eye(group.shape[1],device=m.device)
    vote=(torch.exp(7*(cosine-1))*pair)*(1.-eye)
    strength=vote.topk(3).values
    affinity=(pair*(1.-eye)).topk(3).values
    exposed=1-(m@obs[:,8].reshape(len(m),-1,1))/(union[:,:,None]+1.)
    return torch.cat([overlap,strength,affinity,exposed,(union/(mask.shape[-1]**2)).sqrt()[:,:,None]],2)
def derivatives18(x):
    # Normalized H/V template gradients. Sign-invariant alignment handles illumination reversal.
    dx=x[:,:,:,2:]-x[:,:,:,:-2]
    dy=x[:,:,2:]-x[:,:,:-2]
    return F.pad(dx,(1,1,0,0),'replicate'),F.pad(dy,(0,0,1,1),'replicate')
def edges18(v):
    x,y=derivatives18(v)
    return x.square().sum(1,keepdim=True),y.square().sum(1,keepdim=True),(x*y).sum(1,keepdim=True)
def boundary18(x,y):
    xx,yy,xy=edges18(x)
    aa,bb,ab=edges18(y)
    p=(xx+yy+.0004).sqrt();q=(aa+bb+.0004).sqrt()
    align=((xx*aa+yy*bb+2*ab*xy)/((xx+yy+.003)*(aa+bb+.003))).clamp(0,1)
    response=align*(p*4).clamp_max(1.)*(q*3).clamp_max(1.)
    return torch.cat([p.clamp_max(1.),q.clamp_max(1.),align,response,F.max_pool2d(response,3,1,1)],1)
def unit18(a,b,s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
def res18(v):
    return nn.Sequential(unit18(v,v),nn.Conv2d(v,v,3,1,1,bias=False),nn.GroupNorm(4,v))
def image18(net,row):
    if net is None:return row['token'].float()
    img=row['rgb'].permute(0,3,1,2).contiguous().float()/255.
    mean=img.new_tensor([.485,.456,.406])[None,:,None,None]
    std=img.new_tensor([.229,.224,.225])[None,:,None,None]
    with torch.autocast('cuda',dtype=torch.bfloat16):z=runback(net,(img-mean)/std)
    return F.normalize(z.float(),dim=1)
class Rank18(nn.Module):
    def __init__(self):
        super().__init__()
        self.near=nn.Sequential(unit18(30,28,2),unit18(28,40))
        self.rf=nn.Sequential(nn.Conv2d(256,20,1,bias=False),nn.GroupNorm(4,20),nn.SiLU())
        self.mix=nn.Sequential(unit18(60,48,2),unit18(48,48))
        self.local=res18(48)
        self.pool=nn.Sequential(unit18(48,64,2),unit18(64,64))
        self.compare=nn.Sequential(nn.Linear(128+18,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.07),nn.Linear(96,72),nn.SiLU())
        self.fit=nn.Sequential(nn.Linear(72,40),nn.SiLU(),nn.Linear(40,4))
    def forward(self,d,token):
        assert not set(['orientation','truth','confirmed','angle','tags'])&set(d)
        pos=d['pose'].float()
        n,k=pos.shape[:2]
        mask=d['mask'].float()/255.
        displayed=d['paint'][:,None,None].float().expand(-1,k,-1)
        obs=d['scene'].float()/255.
        # Sampled visible appearance and nominal rendered geometry in the same camera coordinates.
        def grid(g):
            return pos[:,:,None,None,3:5]+grid9(g)[None,None]*1.18*pos[:,:,None,None,5:]
        loc=grid(48)
        scene=crop_stack18(obs,loc)
        ones=crop_stack18(torch.ones_like(obs[:,:1]),loc)
        shape=F.grid_sample(d['surface'].flatten(0,1).float()/255.,loc.flatten(0,1),mode='bilinear',padding_mode='zeros',align_corners=False)
        on=shape[:,:1];rgb=scene[:,1:4]
        depth=shape[:,4:5]-.5*on
        norm=shape[:,1:4]-.5*on
        surface=shape[:,5:]
        diff=boundary18(rgb,torch.cat([on,norm,depth*3,surface],1))
        shade=rgb/(.1+rgb.sum(1,keepdim=True));paint=surface/(.1+surface.sum(1,keepdim=True))
        gap=(paint-shade)*on*displayed.reshape(-1,1,1,1)
        in_shape=on-scene[:,[0,5,6,7]]
        tensor=torch.cat([scene,on,norm,depth,surface,ones,diff,gap,in_shape],1)
        assert tensor.shape[1]==30
        # Build context and scalar evidence for each hypothesis, then predict both absolute and relative scores.
        rate=stats18(obs,mask,pos)
        cover=on.sum((2,3)).clamp_min(1.)
        contrast=(diff[:,3:4]*on).sum((2,3))/cover
        cost=gap.abs().sum((1,2,3))[:,None]/cover
        onimage=(on*ones).sum((2,3))/cover
        metric=torch.cat([contrast,cost,onimage],1).reshape(n,k,3)
        metric=torch.cat([rate,d['fit'][:,:,None].float(),metric,displayed,(pos[:,:,5:6].clamp(.01,4.)).log()],2)
        assert metric.shape[2]==18
        with torch.autocast('cuda',dtype=torch.bfloat16):
            local=self.near(tensor)
            features=self.rf(token*16.)
            sample=crop_stack18(features,grid(24))
            a=self.mix(torch.cat([sample,local],1))
            a=F.silu(a+self.local(a))
            pooled=self.pool(a)
            q=torch.cat([pooled.mean((2,3)),pooled.amax((2,3))],1).view(n,k,-1)
            w=self.compare(torch.cat([q,metric],2))
            logits=self.fit(w)
        return logits.float()
def score18(z):
    # Preserve the scale of each image's evidence, not just its ranking.
    return .64*z[:,:,0].sigmoid()+.22*z[:,:,1].sigmoid()+.14*z[:,:,2].sigmoid()
def cost18(z,y):
    a=(y['angle']<15.).float()
    target=torch.stack([y['yes'],y['value'],a,y['iou']],2)
    cal=F.binary_cross_entropy_with_logits(z,target)
    q=y['value']
    margin=q[:,:,None]-q[:,None]
    strong=margin.clamp_min(0.)*(margin>.025)
    gap=score18(z)
    dis=gap[:,:,None]-gap[:,None]
    loss=(F.softplus(-dis*10)*strong).sum()/strong.sum().clamp_min(1.)
    probs=F.softmax(q*7.,1)
    place=-(probs*F.log_softmax(gap*8.,1)).sum(1).mean()
    return cal+.68*loss+.17*place
