"""Paired residual-stage fine-tuning with explicit image and spatial supervision."""
from common import *

class EarlyEncoder(torch.nn.Module):
    def __init__(self,state=None):
        super().__init__();self.backbone=encoder()
        if state is not None:self.load_state_dict(state)
    def forward(self,x):
        m=self.backbone;x=m.maxpool(m.relu(m.bn1(m.conv1(normalize(x)))));return m.layer2(m.layer1(x))
    def key(self,early,mask):
        f=self.backbone.layer3(early);weight=F.interpolate(mask,size=f.shape[-2:],mode='area');return F.normalize((f*weight).sum((2,3))/weight.sum((2,3)).clamp_min(1e-6),dim=1)

class Comparator(torch.nn.Module):
    def __init__(self,block_state=None,finetune=True):
        super().__init__();self.block=resnet18(weights=None).layer3
        if block_state is not None:self.block.load_state_dict(block_state)
        self.block.requires_grad_(finetune)
        self.spatial=torch.nn.Sequential(torch.nn.Conv2d(643,64,1),torch.nn.SiLU(),torch.nn.Conv2d(64,32,3,padding=1),torch.nn.SiLU())
        self.mask_head=torch.nn.Conv2d(64,1,1);self.image_head=torch.nn.Sequential(torch.nn.Linear(128,32),torch.nn.SiLU(),torch.nn.Linear(32,1))
    def train(self,mode=True):
        super().train(mode)
        for module in self.block.modules():
            if isinstance(module,torch.nn.BatchNorm2d):module.eval()
        return self
    def forward(self,q,r,valid,counts):
        b,k,c,h,w=r.shape;q3=F.normalize(self.block(q),dim=1);r3=F.normalize(self.block(r.reshape(b*k,c,h,w)),dim=1)
        q3=q3[:,None].expand(-1,k,-1,-1,-1).reshape_as(r3);hh,ww=r3.shape[-2:]
        q2=F.normalize(F.adaptive_avg_pool2d(q,(hh,ww)),dim=1);r2=F.normalize(F.adaptive_avg_pool2d(r.reshape(b*k,c,h,w),(hh,ww)),dim=1);q2=q2[:,None].expand(-1,k,-1,-1,-1).reshape_as(r2)
        neighbors=F.unfold(r3,3,padding=1).reshape(b*k,256,9,hh,ww);best=(q3[:,:,None]*neighbors).sum(1).amax(1,keepdim=True)
        v=valid.reshape(b*k,1,hh,ww);features=torch.cat(((q3-r3).abs(),q3-r3,(q2-r2).abs(),1-(q3*r3).sum(1,keepdim=True),1-best,v),1)
        latent=self.spatial(features).reshape(b,k,32,hh,ww);weight=valid*counts[:,:,None,None,None];denom=weight.sum(1).clamp_min(1)
        mean=(latent*weight).sum(1)/denom;variance=((latent-mean[:,None]).square()*weight).sum(1)/denom
        fused=torch.cat((mean,(variance+1e-6).sqrt()),1);mask=self.mask_head(fused);pooled=torch.cat((fused.mean((2,3)),fused.flatten(2).topk(16,dim=2).values.mean(2)),1)
        return self.image_head(pooled).flatten(),F.interpolate(mask,size=(48,48),mode='bilinear',align_corners=False)

def inputs(cache,ids,device='cuda',flip=False):
    q=cache['query'][ids].to(device).float();r=cache['reference'][ids].to(device).float();v=cache['valid'][ids].to(device).float();n=cache['counts'][ids].to(device).float()
    if flip:q=q.flip(-1);r=r.flip(-1);v=v.flip(-1)
    return q,r,v,n

@torch.inference_mode()
def infer(model,cache,ids,device='cuda'):
    model.eval();scores=[];maps=[]
    for batch in ids.split(8):
        logit,mask=model(*inputs(cache,batch,device));scores.append(logit.sigmoid().cpu());maps.append(mask.sigmoid().cpu())
    return torch.cat(scores),torch.cat(maps)
