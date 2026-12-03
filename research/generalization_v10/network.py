"""Frozen first eleven transformer blocks, optional genuine last-block fine tuning."""
from common import *
import copy
from dinov2.hub.backbones import dinov2_vits14_reg

def foundation():
    m=dinov2_vits14_reg(pretrained=False)
    m.load_state_dict(torch.load(ROOT/'weights/dinov2_vits14_reg4_pretrain.pth',map_location='cpu',weights_only=True))
    return m.eval()

@torch.inference_mode()
def prefix(m,x):
    x=m.prepare_tokens_with_masks(normalize(x))
    for b in m.blocks[:-1]:x=b(x)
    return x

class Tail(torch.nn.Module):
    def __init__(self,base,tuned):
        super().__init__();self.block=copy.deepcopy(base.blocks[-1]);self.norm=copy.deepcopy(base.norm);self.tuned=tuned
        for p in self.parameters():p.requires_grad_(tuned)
    def forward(self,x):return self.norm(self.block(x.float()))

def patches(t):return F.normalize(t[:,5:,:],dim=-1).transpose(1,2).reshape(-1,384,24,24)

def local_distance(a,b):
    # At each expected location find the nearest feature within one patch of the observed location.
    neighbors=F.unfold(b,3,padding=1).reshape(-1,384,9,24,24)
    return 1-(a[:,:,None]*neighbors).sum(1).max(1,keepdim=True).values

class Lego(torch.nn.Module):
    def __init__(self,base,tuned):
        super().__init__();self.tail=Tail(base,tuned)
        self.dense=torch.nn.Sequential(torch.nn.Conv2d(771,32,1),torch.nn.GELU(),torch.nn.Conv2d(32,32,3,padding=1),torch.nn.GELU())
        self.mask=torch.nn.Conv2d(32,1,1)
        self.image=torch.nn.Sequential(torch.nn.Linear(66,16),torch.nn.GELU(),torch.nn.Linear(16,1))
    def forward(self,q,r,valid):
        qt=self.tail(q);rt=self.tail(r);a=patches(qt);b=patches(rt)
        z=torch.cat((a-b,(a-b).abs(),1-(a*b).sum(1,keepdim=True),local_distance(a,b),local_distance(b,a)),1)*valid
        h=self.dense(z);mask=self.mask(h);v=torch.cat((h,mask),1)*valid
        pool=torch.cat((v.mean((2,3)),v.flatten(2).topk(29,dim=2).values.mean(2)),1)
        return self.image(pool).flatten(),mask,qt,rt

class Origami(torch.nn.Module):
    def __init__(self,base,tuned):
        super().__init__();self.tail=Tail(base,tuned)
        self.head=torch.nn.Sequential(torch.nn.Linear(768,32),torch.nn.GELU(),torch.nn.Linear(32,1))
    def forward(self,q):
        t=self.tail(q);return self.head(torch.cat((t[:,0],t[:,5:].mean(1)),1)).sigmoid().flatten(),t

def anchor(current,teacher):return (1-F.cosine_similarity(current[:,5:],teacher[:,5:].float(),dim=-1)).mean()

def optimizer(m):
    tail=[p for p in m.tail.parameters() if p.requires_grad]
    head=[p for n,p in m.named_parameters() if not n.startswith('tail.') and p.requires_grad]
    return torch.optim.AdamW([{'params':head,'lr':5e-4},{'params':tail,'lr':1e-5}],weight_decay=.001)

def change(initial,m):
    return {k:float((v.detach().cpu()-initial[k]).abs().max()) for k,v in m.tail.state_dict().items()}
