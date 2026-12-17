"""Paired RGB comparison. V5 uses an independent pose-matched CAD rendering for each query."""
import torch
from torch import nn
import torch.nn.functional as F
from data5 import require
MODEL='facebook/dinov3-vitb16-pretrain-lvd1689m'
REV='5931719e67bbdb9737e363e781fb0c67687896bc'

def backbone(local=None):
    from transformers import AutoModel
    m=AutoModel.from_pretrained(str(local) if local else MODEL,revision=None if local else REV,local_files_only=True,trust_remote_code=False)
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
        t=torch.arange(1024)
        xy=torch.stack((t%32,t//32),-1).float()
        delta=xy[:,None]-xy[None,:]
        self.register_buffer('xy',xy,persistent=False)
        self.register_buffer('bias',(-.18*delta.square().sum(-1)).masked_fill(
            delta.abs().amax(-1)>2,float('-inf')),persistent=False)
        self.middle=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,48))
        self.late=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,48))
        self.match=nn.Linear(96,48,bias=False)
        self.local=nn.Sequential(nn.Conv2d(96+7,64,1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU())
        self.evidence=nn.Conv2d(32,1,1)
        self.head=nn.Sequential(nn.LayerNorm(64+3),nn.Linear(67,48),nn.GELU(),nn.Dropout(.25),nn.Linear(48,1))
        encoder.layer[7].register_forward_hook(self._capture)

    def _capture(self,module,args,out):
        self._mid=(out[0] if isinstance(out,tuple) else out).detach()

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        self.encoder.layer[-1].train(mode and self.tune)
        return self

    def forward(self,rgb,aux=False):
        # Training is [match, label, ref/query, H, W, RGB]. Inference is [pair, ref/query, H, W, RGB].
        if aux:
            require(rgb.ndim==6 and rgb.shape[1:3]==(2,2),'Expected two independent reference/query pairs')
            rgb=rgb.flatten(0,1)
        b,n=rgb.shape[:2]
        require(n==2 and rgb.shape[2:]==(512,512,3),'Invalid input')
        x=rgb.flatten(0,1).permute(0,3,1,2).float()/255
        if self.training and aux:
            # Share illumination jitter across labels, different for reference vs query.
            gain=.94+.12*torch.rand(b//2,2,1,1,1,device=x.device)
            x=(x*gain.repeat_interleave(2,0).flatten(0,1)).clamp(0,1)
        self._mid=None
        with torch.set_grad_enabled(self.tune and torch.is_grad_enabled()):
            t=self.encoder(pixel_values=(x-self.mean)/self.std).last_hidden_state
        require(self._mid is not None and t.size(1)==1025+self.encoder.config.num_register_tokens,'Unexpected DINO tokens')
        last=t[:,-1024:]
        mid=self._mid[:,-1024:]
        self._mid=None
        z=torch.cat([self.middle(mid),self.late(last)],-1)
        def split(tensor):
            y=tensor.reshape(b,n,1024,-1)
            return y[:,:1].expand(-1,n-1,-1,-1).flatten(0,1),y[:,1:].flatten(0,1)
        with torch.autocast(device_type=x.device.type,enabled=False):
            ref,query=split(z.float())
            r,q=split(F.normalize(last.float(),dim=-1))
            kr,kq=split(F.normalize(self.match(z.float()),dim=-1))
            cos=q@r.transpose(1,2)
            sim=12*cos+4*(kq@kr.transpose(1,2))+self.bias
            weights=sim.softmax(-1)
            reverse=sim.softmax(1)
            aligned=weights@ref
            flow=(weights@self.xy-self.xy)/2
            # Preserve displacement and lack of mutual correspondence as error signals.
            extras=torch.cat([flow,flow.abs().sum(-1,keepdim=True),
                (1-(weights*reverse).sum(-1,keepdim=True)),
                1-(weights*cos).sum(-1,keepdim=True),
                1-cos.diagonal(dim1=1,dim2=2).unsqueeze(-1),
                1-weights.amax(-1,keepdim=True)],-1)
            diff=torch.cat([(query-aligned).abs(),extras],-1)
        feat=self.local(diff.transpose(1,2).reshape(-1,103,32,32))
        evidence=self.evidence(feat).squeeze(1).float()
        patch=evidence.flatten(1)
        pools=torch.stack([patch.mean(1),patch.topk(4,1).values.mean(1),patch.topk(24,1).values.mean(1)],1)
        flat=feat.flatten(2)
        stats=torch.cat((flat.mean(2),flat.topk(12,2).values.mean(2),pools),1)
        logits=self.head(stats).flatten().float()+.25*pools[:,1]
        return (logits,evidence) if aux else logits

    def delta(self):
        return {k:p.detach().cpu().clone() for k,p in self.named_parameters() if p.requires_grad}
    def restore(self,state):
        require(set(state)=={k for k,p in self.named_parameters() if p.requires_grad},'Incompatible checkpoint')
        self.load_state_dict(state,strict=False)

