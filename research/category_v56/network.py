"""Single-image local LEGO evidence and legacy probabilities, inferred without boxes."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R/"category_v55"))
import router as previous
from router import LABELS, MEAN, STD, digest, read, read_image, route, write_json

SIZE = 384
GRID = 48


def frame_transform(width,height):
    ratio = SIZE/max(width,height)
    w,h = max(1,round(width*ratio)), max(1,round(height*ratio))
    return (SIZE-w)//2,(SIZE-h)//2,w,h


def fit_frame(im):
    left,top,w,h = frame_transform(*im.size)
    canvas = Image.new("RGB",(SIZE,SIZE),(128,128,128))
    canvas.paste(im.resize((w,h),Image.Resampling.BILINEAR),(left,top))
    return np.asarray(canvas)


def cells(size, boxes):
    left,top,w,h = frame_transform(*size)
    axis = (np.arange(GRID)+.5)*SIZE/GRID
    mask = np.zeros((GRID,GRID),bool)
    for x,y,x1,y1 in boxes:
        assert 0<=x<x1<=1 and 0<=y<y1<=1
        xs,ys = (axis>=left+x*w)&(axis<left+x1*w),(axis>=top+y*h)&(axis<top+y1*h)
        if not xs.any():
            xs[np.argmin(abs(axis-(left+(x+x1)*.5*w)))] = True
        if not ys.any():
            ys[np.argmin(abs(axis-(top+(y+y1)*.5*h)))] = True
        mask |= ys[:,None]&xs
    return torch.from_numpy(mask)


class Extractor:
    def __init__(self, device):
        self.device = torch.device(device)
        self.encoder = previous.Encoders(self.device)
        self.old = previous.load_head(self.device)

    @torch.inference_mode()
    def batch(self, images):
        views,_,linear,tuned = self.encoder.batch(images)
        prior = previous.predict_probs(self.old,views,linear,tuned)
        x = torch.from_numpy(np.stack([fit_frame(im) for im in images])).to(self.device)
        x = x.permute(0,3,1,2).float()/255
        x = (x-x.new_tensor(MEAN)[None,:,None,None])/x.new_tensor(STD)[None,:,None,None]
        early = None
        for i,block in enumerate(self.encoder.linear.features):
            x = block(x)
            if i==3:
                early = x
            if i==8:
                break
        valid = torch.stack([cells(im.size,[(0,0,1,1)]) for im in images]).to(self.device)
        return early,x,valid,prior


def peak(score, mask):
    flat = score.masked_fill(~mask,-1000.).flatten(1)
    count = mask.flatten(1).sum(1).clamp(min=1,max=4)
    values = flat.topk(4,dim=1).values
    used = torch.arange(4,device=score.device)[None,:] < count[:,None]
    return (values*used).sum(1)/count


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.early = nn.Sequential(nn.Conv2d(24,32,1),nn.GELU())
        self.middle = nn.Sequential(nn.Conv2d(48,32,1),nn.GELU())
        self.local = nn.Sequential(nn.Conv2d(64,48,3,padding=1),nn.GELU(),nn.Conv2d(48,1,1))
        self.paper_or_other = nn.Sequential(nn.Linear(64,40),nn.GELU(),nn.Linear(40,1))

    def forward(self, early, middle, valid, prior):
        a = self.early(F.normalize(early.float(),dim=1)*(24**.5))
        b = self.middle(F.normalize(middle.float(),dim=1)*(48**.5))
        raw = torch.cat([a,F.interpolate(b,size=a.shape[-2:],mode="bilinear",align_corners=False)],1)
        score = self.local(raw).squeeze(1)
        local_logit = peak(score,valid)
        old = prior.float().clamp(1e-5,1-1e-5)
        lego_logit = .75*local_logit + .25*torch.logit(old[:,1])
        summary = (raw*valid[:,None]).sum((2,3))/valid.sum((1,2))[:,None]
        conditional = .5*self.paper_or_other(summary)[:,0]+.5*(old[:,0].log()-old[:,2].log())
        lego = F.logsigmoid(lego_logit)
        other = F.logsigmoid(-lego_logit)
        return torch.stack([other+F.logsigmoid(conditional),lego,other+F.logsigmoid(-conditional)],1),score,lego_logit


def load_model(arm,device):
    name = {"v56":"paired.pt","endpoints":"endpoints.pt"}[arm]
    if digest(HERE/name)!=read(HERE/"frozen.json")["files"][name]:
        raise ValueError("Model checksum mismatch")
    model = Evidence().to(device)
    model.load_state_dict(torch.load(HERE/name,map_location="cpu",weights_only=True))
    return model.eval()
