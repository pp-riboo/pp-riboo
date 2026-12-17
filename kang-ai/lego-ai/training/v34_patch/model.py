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

class Detector(nn.Module):
    def __init__(self,encoder,blocks=2):
        super().__init__()
        require(1<=blocks<=len(encoder.layer),'Fine-tune at least one transformer block')
        self.encoder=encoder.requires_grad_(False)
        self.blocks=blocks
        for layer in encoder.layer[-blocks:]:layer.requires_grad_(True)
        encoder.norm.requires_grad_(True)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None],persistent=False)
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None],persistent=False)
        xy=torch.arange(1024)
        xy=torch.stack([xy%32,xy//32],-1).float()
        self.register_buffer('near',((xy[:,None]-xy[None,:]).abs().amax(-1)<=2),persistent=False)
        self.register_buffer('xy',xy,persistent=False)
        self.reduce=nn.Sequential(nn.Linear(encoder.config.hidden_size,96),nn.LayerNorm(96))
        self.compare=nn.Sequential(nn.Conv2d(96*5+7,128,1,bias=False),nn.GroupNorm(8,128),nn.GELU(),
            nn.Conv2d(128,96,3,padding=1,bias=False),nn.GroupNorm(8,96),nn.GELU(),
            nn.Conv2d(96,96,3,padding=1,bias=False),nn.GroupNorm(8,96),nn.GELU())
        self.location=nn.Conv2d(96,3,1)
        nn.init.constant_(self.location.bias,-3.)
        # Dense four-way supervision: background and three types of assembly error.
        self.patch_type=nn.Sequential(nn.Conv2d(96,64,3,padding=1,bias=False),nn.GroupNorm(8,64),
                                      nn.GELU(),nn.Conv2d(64,4,1))
        self.classify=nn.Sequential(nn.LayerNorm(96*5+6),nn.Linear(96*5+6,192),nn.GELU(),
                                    nn.Dropout(.3),nn.Linear(192,5))
    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        for layer in self.encoder.layer[-self.blocks:]:layer.train(mode)
        self.encoder.norm.train(mode)
        return self
    def forward(self,rgb):
        # Input [batch,2,H,W,3]. No query mask, camera, pose or depth is accepted.
        b=rgb.shape[0]
        x=rgb.flatten(0,1).permute(0,3,1,2).float()/255
        if self.training:
            # Independent, modest exposure changes. Geometric flips are paired in engine.forward.
            x=(x*(.94+.12*torch.rand(len(x),1,1,1,device=x.device))).clamp(0,1)
        tokens=self.encoder(pixel_values=(x-self.mean)/self.std).last_hidden_state
        require(tokens.shape[1]==1025+int(self.encoder.config.num_register_tokens),'Wrong token layout')
        t=tokens[:,-1024:].reshape(b,2,1024,-1)
        r,q=F.normalize(t.float(),dim=-1).unbind(1)
        rp,qp=self.reduce(t).unbind(1)
        # Similarity vectors use the 25 nearest grid positions only. Direct deltas
        # remain visible even if a nearby wrong-position part is an excellent match.
        with torch.autocast('cuda',enabled=False):
            sim=torch.bmm(q,r.transpose(1,2)).clamp(-1,1)
            local=sim.masked_fill(~self.near,float('-inf'))
            qr=(local*16).softmax(2)
            rq=(local.transpose(1,2)*16).softmax(2)
            # Soft local matches from each query toward the reference, plus reverse
            # evidence indexed at the corresponding nominal reference patch.
            aligned=qr@rp.float()
            dx=(qr@self.xy-self.xy)/2
            rev=(rq@self.xy-self.xy)/2
            d=torch.stack([1-sim.diagonal(dim1=1,dim2=2),1-local.amax(2),1-local.amax(1)],-1)
            fused=torch.cat([qp.float(),rp.float(),(qp-rp).abs().float(),
                             (qp.float()-aligned).abs(),(rp.float()-rq@qp.float()).abs(),d,dx,rev],-1)
        z=self.compare(fused.transpose(1,2).reshape(b,-1,32,32))
        loc=self.location(z).float()
        a=z.float().flatten(2)
        patch=self.patch_type(z).float()
        with torch.autocast('cuda',enabled=False):
            # Pool each predicted region separately. Neither mask nor label is a model input.
            weights=loc.flatten(2).softmax(2)
            regions=torch.bmm(weights,a.transpose(1,2)).flatten(1)
            margins=(patch[:,1:]-patch[:,:1]).flatten(2)
            strongest=margins.topk(4,dim=2).values.mean(2)
            focus=(weights[:,0:1]*margins).sum(2)
            stats=torch.cat([a.mean(2),a.amax(2),regions,strongest,focus],1)
        scores=self.classify(stats).float()
        return dict(logits=scores[:,:4],binary=scores[:,4],loc=loc,patch=patch)

    def delta(self):
        return {n:p.detach().cpu() for n,p in self.named_parameters() if p.requires_grad}
    def restore(self,delta):
        expected={n for n,p in self.named_parameters() if p.requires_grad}
        require(set(delta)==expected,'Checkpoint parameter set mismatch')
        self.load_state_dict(delta,strict=False)

def objective(out,labels,is_error,target,cw,binary_weight):
    valid=labels.ne(-100)
    # Partially observable errors contribute to binary loss only.
    ce=F.cross_entropy(out['logits'],labels,weight=cw,ignore_index=-100,reduction='none')
    bce=F.binary_cross_entropy_with_logits(out['binary'],is_error.float(),reduction='none')
    binary=bce*binary_weight[is_error]
    logits=out['loc']
    p=logits.sigmoid()
    pix=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    focal=pix*(p-target).square()
    dims=(-2,-1)
    pos=target.sum(dims)
    # Normalize positives and negatives separately so a tiny part is not lost.
    pf=(focal*target).sum(dims)/pos.clamp_min(1)
    nf=(focal*(1-target)).sum(dims)/(1-target).sum(dims).clamp_min(1)
    dice=1-(2*(p*target).sum(dims)+1)/((p+target).sum(dims)+1)
    seg=(pf+nf+(pos>0)*dice)
    seg=(seg[:,0]+.5*seg[:,1]+.5*seg[:,2])/2
    # The union defines where a class label applies. Supervise hard background
    # separately so that a tiny rotated piece can compete with 1000+ negatives.
    fg=target[:,0]
    ids=labels.clamp_min(0)[:,None,None]*fg.long()
    patch_ce=F.cross_entropy(out['patch'],ids,reduction='none')
    pos_loss=(patch_ce*fg).sum(dims)/fg.sum(dims).clamp_min(1)
    neg_loss=(patch_ce*(1-fg)).flatten(1).topk(64,dim=1).values.mean(1)
    dense=pos_loss+neg_loss
    return (ce+.5*binary+valid.float()*(seg+.3*dense)).mean()
