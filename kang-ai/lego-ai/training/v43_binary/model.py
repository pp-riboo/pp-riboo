"""Shared DINOv3 encoder with bidirectional patch comparison on the query grid."""
import torch
from torch import nn
import torch.nn.functional as F
from archive import MODEL,REV,require

def backbone():
    from transformers import AutoModel
    m=AutoModel.from_pretrained(MODEL,revision=REV,local_files_only=True,trust_remote_code=False)
    require(m.config.hidden_size==768 and m.config.patch_size==16 and len(m.layer)==12,'Expected DINOv3 ViT-B/16')
    return m

class Compare(nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder.requires_grad_(False)
        encoder.layer[-1].requires_grad_(True)
        encoder.norm.requires_grad_(True)
        self.tune=True
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)
        xy=torch.arange(1024)
        xy=torch.stack([xy%32,xy//32],-1)
        self.register_buffer('near',((xy[:,None]-xy[None,:]).abs().amax(-1)<=2),persistent=False)
        self.project=nn.Sequential(nn.Linear(768,64),nn.LayerNorm(64))
        self.local=nn.Sequential(nn.Conv2d(67,64,1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU())
        self.head=nn.Sequential(nn.LayerNorm(32*2+64+6),nn.Linear(134,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,1))

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        self.encoder.layer[-1].train(mode and self.tune)
        return self

    def forward(self,rgb):
        b=len(rgb)
        if self.training:
            flip=torch.rand((b,1,1,1,1),device=rgb.device)<.5
            rgb=torch.where(flip,rgb.flip(3),rgb)
        x=rgb.flatten(0,1).permute(0,3,1,2).float()/255
        if self.training:
            x=(x*(.96+.08*torch.rand(len(x),1,1,1,device=x.device))).clamp(0,1)
        with torch.set_grad_enabled(self.tune and torch.is_grad_enabled()):
            t=self.encoder(pixel_values=(x-self.mean)/self.std).last_hidden_state
        require(t.size(1)==1025+self.encoder.config.num_register_tokens,'Unexpected DINO tokens')
        patches=t[:,-1024:].reshape(b,2,1024,768)
        with torch.autocast(device_type=x.device.type,enabled=False):
            r,q=F.normalize(patches.float(),dim=-1).unbind(1)
            sim=torch.bmm(q,r.transpose(1,2)).masked_fill(~self.near,-2)
            dist=1-torch.stack((sim.diagonal(dim1=1,dim2=2),sim.amax(1),sim.amax(2)),1)
        a,c=self.project(patches).unbind(1)
        diff=(a-c).abs().transpose(1,2)
        feat=self.local(torch.cat([diff,dist],1).reshape(b,67,32,32)).flatten(2)
        u,v=self.project(t[:,0]).view(b,2,-1).unbind(1)
        stats=[(u-v).abs()]
        for f in (feat,dist):
            stats.extend([f.mean(-1),f.topk(12,dim=-1).values.mean(-1)])
        return self.head(torch.cat(stats,1)).flatten()

    def delta(self):
        return {k:p.detach().cpu().clone() for k,p in self.named_parameters() if p.requires_grad}

    def restore(self,state):
        require(set(state)=={k for k,p in self.named_parameters() if p.requires_grad},'Incompatible checkpoint')
        self.load_state_dict(state,strict=False)
