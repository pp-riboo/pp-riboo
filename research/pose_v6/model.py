"""Spatially constrained reference differences; approximate region adjacency, not part IDs."""
from common import *

class Encoder(torch.nn.Module):
    def __init__(self,state=None):super().__init__();self.backbone=encoder(state)
    def forward(self,x):
        m=self.backbone;x=m.maxpool(m.relu(m.bn1(m.conv1(x))));a=m.layer1(x);b=m.layer2(a);c=m.layer3(b);d=m.layer4(c)
        maps=[F.normalize(F.interpolate(z,size=(48,48),mode='bilinear',align_corners=False),dim=1) for z in [a,b,c]]
        return maps,F.normalize(d.mean((2,3)),dim=1)
class SpatialHead(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Conv2d(471,32,1),torch.nn.SiLU(),torch.nn.Conv2d(32,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,1,1))
    def forward(self,x):return self.net(x)
def tensor(a,device='cuda'):return torch.from_numpy(a.copy()).permute(2,0,1)[None].to(device).float()
@torch.inference_mode()
def pair_features(enc,q,r,valid,device='cuda'):
    qx=tensor(q,device);rx=tensor(r,device);qm,_=enc(normalize(qx));rm,_=enc(normalize(rx));channels=[]
    for a,b in zip(qm,rm):
        channels.extend([(a-b).abs(),(1-(a*b).sum(1,keepdim=True)).clamp_min(0)])
        # Explicit local relation changes across up/down/left/right neighbors after alignment.
        for axis,shift in [(2,1),(2,-1),(3,1),(3,-1)]:
            da=(a*a.roll(shift,axis)).sum(1,keepdim=True);db=(b*b.roll(shift,axis)).sum(1,keepdim=True);rel=(da-db).abs()
            if axis==2:rel[:,:,0 if shift==1 else -1,:]=0
            else:rel[:,:,:,0 if shift==1 else -1]=0
            channels.append(rel)
    qa=F.interpolate(qx/255.,size=(48,48),mode='bilinear',align_corners=False);ra=F.interpolate(rx/255.,size=(48,48),mode='bilinear',align_corners=False)
    channels.extend([qa-ra,(qa-ra).abs()])
    qgray=qa.mean(1,keepdim=True);rgray=ra.mean(1,keepdim=True)
    lap=qgray-F.avg_pool2d(qgray,3,1,1)-(rgray-F.avg_pool2d(rgray,3,1,1));channels.append(lap.abs())
    validity=F.interpolate(torch.from_numpy(valid.copy()).to(device).float()[None,None],size=(48,48),mode='nearest');channels.append(validity)
    result=torch.cat(channels,1);assert result.shape[1]==471
    return result[0].half().cpu()
def image_score(p):return p.flatten(1).topk(23,dim=1).values.mean(1)
def auc(y,s):
    y=np.asarray(y);s=np.asarray(s);a=s[y==1];b=s[y==0];return float(((a[:,None]>b)+.5*(a[:,None]==b)).mean())
def mask_ap(prob,target):
    p=prob.flatten();y=target.flatten().bool();order=p.argsort(descending=True);labels=y[order].float()
    return float(((labels.cumsum(0)/torch.arange(1,len(labels)+1))*labels).sum()/labels.sum().clamp_min(1))
@torch.inference_mode()
def infer(head,x):
    head.eval();return torch.cat([(head(b.cuda().float()).sigmoid()*b[:,-1:].cuda().float()).cpu() for b in x.split(16)])
