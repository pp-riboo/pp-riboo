"""Public reference-conditioned local comparison; no ground truth in preprocessing."""
import cv2, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small
from PIL import Image,ImageOps
SIZE=320
def crop(image):
    a=np.array(ImageOps.exif_transpose(image).convert('RGB').resize((SIZE,SIZE)),copy=True)
    border=np.concatenate([a[:8].reshape(-1,3),a[-8:].reshape(-1,3),a[:,:8].reshape(-1,3),a[:,-8:].reshape(-1,3)])
    bg=np.median(border,axis=0);fg=(np.max(np.abs(a.astype(float)-bg),axis=2)>35).astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(fg,8)
    candidates=[s for s in stats[1:] if s[4]>SIZE*SIZE*.03]
    if candidates:
        x,y,w,h,_=max(candidates,key=lambda s:s[4]);pad=16;x0=max(0,int(x)-pad);y0=max(0,int(y)-pad);x1=min(SIZE,int(x+w)+pad);y1=min(SIZE,int(y+h)+pad)
    else:x0,y0,x1,y1=0,0,SIZE,SIZE
    return cv2.resize(a[y0:y1,x0:x1],(SIZE,SIZE)),(x0,y0,x1,y1)
def pair(query,reference):
    q,box=crop(query);r,_=crop(reference);gray=lambda a:cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype('float32')/255
    warp=np.eye(2,3,dtype='float32');accepted=False;cc=0.
    try:
        cc,w=cv2.findTransformECC(gray(q),gray(r),warp,cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,60,1e-4),None,5)
        angle=abs(float(np.degrees(np.arctan2(w[1,0],w[0,0]))))
        if cc>=.75 and angle<=12 and float(np.linalg.norm(w[:,2]))<=40:
            aligned=cv2.warpAffine(r,w,(SIZE,SIZE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101);accepted=True
        else:aligned=r
    except cv2.error:aligned=r
    return q,r,aligned,box,{'accepted':accepted,'ecc':float(cc)}
def tensor(a):return torch.from_numpy(a.copy()).permute(2,0,1)
def norm(x):
    x=x.float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
class PositiveHead(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.tensor([[-1.,-2.,-4.]]));self.bias=nn.Parameter(torch.zeros(1))
    def forward(self,x):return F.linear(x,F.softplus(self.weight),self.bias)
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.features=mobilenet_v3_small(weights=None).features[:4]
        self.segment=nn.Sequential(nn.Conv2d(166,48,3,padding=1),nn.ReLU(),nn.Conv2d(48,24,3,padding=1),nn.ReLU(),nn.Conv2d(24,1,1))
        self.classify=PositiveHead()
    def encode(self,x):
        low=self.features[:2](norm(x));high=self.features[2:](low)
        return torch.cat([low,F.interpolate(high,low.shape[-2:],mode='bilinear',align_corners=False)],1)
    def forward(self,q,r,a):
        fq=self.encode(q);fr=self.encode(r);fa=self.encode(a)
        # Keep original residual even when matching is accepted; local matching cannot erase it.
        local=torch.stack([(fq-torch.roll(fa,(dy,dx),(2,3))).abs() for dy in (-1,0,1) for dx in (-1,0,1)]).amin(0)
        raw=F.interpolate((q.float()-r.float()).abs()/255,fq.shape[-2:],mode='bilinear',align_corners=False)
        aligned=F.interpolate((q.float()-a.float()).abs()/255,fq.shape[-2:],mode='bilinear',align_corners=False)
        seg=self.segment(torch.cat([fq,fr,(fq-fr).abs(),local,raw,aligned],1))
        flat=seg.flatten(1);stats=torch.stack([flat.topk(8,dim=1).values.mean(1),flat.topk(64,dim=1).values.mean(1),flat.mean(1)],1)
        return self.classify(stats).squeeze(1),seg
