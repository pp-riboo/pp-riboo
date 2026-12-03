"""Multi-normal-reference residual learning. No error truth in retrieval/inference."""
import cv2,numpy as np,torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18
from PIL import Image,ImageOps
SIZE=320; GRID=40
def crop(image):
    a=np.array(ImageOps.exif_transpose(image).convert('RGB').resize((SIZE,SIZE)),copy=True)
    border=np.concatenate([a[:8].reshape(-1,3),a[-8:].reshape(-1,3),a[:,:8].reshape(-1,3),a[:,-8:].reshape(-1,3)])
    bg=np.median(border,axis=0);fg=(np.max(np.abs(a.astype(float)-bg),axis=2)>35).astype('uint8')
    _,_,stats,_=cv2.connectedComponentsWithStats(fg,8);candidates=[s for s in stats[1:] if s[4]>SIZE*SIZE*.03]
    if candidates:
        x,y,w,h,_=max(candidates,key=lambda s:s[4]);x0=max(0,int(x)-16);y0=max(0,int(y)-16);x1=min(SIZE,int(x+w)+16);y1=min(SIZE,int(y+h)+16)
    else:x0,y0,x1,y1=0,0,SIZE,SIZE
    return cv2.resize(a[y0:y1,x0:x1],(SIZE,SIZE)),(x0,y0,x1,y1)
class Encoder(nn.Module):
    def __init__(self):super().__init__();self.backbone=resnet18(weights=None)
    def forward(self,x):
        x=(x.float()/255-x.new_tensor([.485,.456,.406],dtype=torch.float32)[None,:,None,None])/x.new_tensor([.229,.224,.225],dtype=torch.float32)[None,:,None,None]
        b=self.backbone;x=b.maxpool(b.relu(b.bn1(b.conv1(x))));a=b.layer1(x);c=b.layer2(a);d=b.layer3(c)
        return torch.cat([F.normalize(F.interpolate(z,(GRID,GRID),mode='bilinear',align_corners=False),dim=1) for z in (a,c,d)],1)
def tensor(a):return torch.from_numpy(a.copy()).permute(2,0,1)
@torch.no_grad()
def encode_image(enc,image,device):
    a,box=crop(image);x=tensor(a)[None].to(device);features=enc(x)[0]
    rgb=F.interpolate(x.float()/255,(GRID,GRID),mode='bilinear',align_corners=False)[0]
    return dict(features=features.cpu().half(),rgb=rgb.cpu().half(),box=box)
def view_distance(q,bank):
    # Coarse spatial descriptors retain pose; robust trimmed mean avoids one missing part dominating retrieval.
    qa=F.normalize(F.adaptive_avg_pool2d(q[None],(8,8)),dim=1)
    ba=F.normalize(F.adaptive_avg_pool2d(bank,(8,8)),dim=1)
    d=(1-(qa*ba).sum(1)).flatten(1).clamp_min(0)
    return d.sort(1).values[:,:52].mean(1)
def shift(x,dy,dx):
    # Replication padding, never wrap features across image boundaries.
    p=F.pad(x,(2,2,2,2),mode='replicate');return p[...,2+dy:2+dy+GRID,2+dx:2+dx+GRID]
def nearest(q,r):
    shifts=[(dy,dx) for dy in range(-2,3) for dx in range(-2,3)]
    costs=torch.stack([1-(q*shift(r,dy,dx)).sum(1)/3 for dy,dx in shifts],1)
    _,ids=costs.min(1);matched=torch.zeros_like(r)
    for i,(dy,dx) in enumerate(shifts):matched+=shift(r,dy,dx)*(ids==i)[:,None]
    return matched,costs.min(1).values
@torch.no_grad()
def residual(q,bank,k,device='cuda'):
    qf=q['features'].to(device).float();bf=torch.stack([b['features'] for b in bank]).to(device).float()
    distances=view_distance(qf,bf);ids=distances.argsort()[:min(k,len(bank))];refs=bf[ids];queries=qf[None].expand(len(ids),-1,-1,-1)
    match,forward=nearest(queries,refs);_,reverse=nearest(refs,queries)
    parts=[];start=0
    for channels in (64,128,256):
        parts.append((1-(queries[:,start:start+channels]*match[:,start:start+channels]).sum(1,keepdim=True)).clamp_min(0));start+=channels
    qr=q['rgb'].to(device).float()[None];rr=torch.stack([bank[int(i)]['rgb'] for i in ids]).to(device).float()
    # Raw color is a supplemental residual, never a sole missing signal.
    color=(qr-rr).abs();direct=(1-(queries*refs).sum(1,keepdim=True)/3).clamp_min(0)
    view=distances[ids,None,None,None].expand(-1,1,GRID,GRID)
    per=torch.cat([*parts,color,forward[:,None],reverse[:,None],direct,view],1)
    combined=torch.cat([per[0],per.median(0).values],0)
    return combined.cpu(),dict(nearest_view_distance=float(distances[ids[0]]),reference_indices=ids.cpu().tolist())
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.segment=nn.Sequential(nn.Conv2d(20,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1))
        self.weights=nn.Parameter(torch.zeros(4));self.bias=nn.Parameter(torch.tensor(-1.))
    def forward(self,x):
        seg=self.segment(x);flat=seg.flatten(1)
        stats=torch.stack([flat.topk(n,1).values.mean(1) for n in (4,16,64,160)],1)
        score=(stats*F.softplus(self.weights)[None]).mean(1)+self.bias
        return score,seg
