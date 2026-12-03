"""Learn missing-region evidence from real query/reference photographs."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "multiview_v29"
sys.path.insert(0,str(OLD))
import core as prior

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def write(p,v):
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

@lru_cache(maxsize=256)
def visual(path):
    with Image.open(path) as im:
        rgb,box=prior.crop(im)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    kp,des=cv2.SIFT_create(nfeatures=450).detectAndCompute(gray,None)
    points=np.float32([k.pt for k in kp])
    return rgb,box,points,des

def edges(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray,45,105)>0

def compare(query,reference):
    q,_,qp,qd=query
    r,_,rp,rd=reference
    good=[]
    if rd is not None and qd is not None and len(qd)>1 and len(rd)>1:
        for pair in cv2.BFMatcher().knnMatch(rd,qd,k=2):
            if len(pair)==2 and pair[0].distance<.74*pair[1].distance:
                good.append(pair[0])
    transform=None
    confidence=0.
    if len(good)>=8:
        src=np.float32([rp[m.queryIdx] for m in good])
        dst=np.float32([qp[m.trainIdx] for m in good])
        a,valid=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=4)
        if a is not None:
            inliers=valid.ravel().astype(bool)
            spread=np.ptp(src[inliers],axis=0)
            scale=np.hypot(a[0,0],a[1,0])
            if (inliers.sum()>=7 and inliers.mean()>=.35 and spread.min()>35
                    and .68<scale<1.45 and abs(a[1,0])<.55 and np.abs(a[:,2]).max()<125):
                transform=a
                confidence=float(min(1.,inliers.sum()/20)*inliers.mean())
    if transform is None:
        transform=np.float32([[1,0,0],[0,1,0]])
    ref=cv2.warpAffine(r,transform,(320,320),borderMode=cv2.BORDER_REPLICATE)
    visible=cv2.warpAffine(np.ones((320,320),np.uint8),transform,(320,320))
    def foreground(rgb):
        pix=rgb.astype(np.float32)
        border=np.concatenate([pix[0],pix[-1],pix[:,0],pix[:,-1]])
        return np.clip(np.abs(pix-np.median(border,axis=0)).max(2)/80,0,1)
    qfg, rfg=foreground(q),foreground(ref)
    qe,re=edges(q),edges(ref)
    near_q=cv2.dilate(qe.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    near_r=cv2.dilate(re.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)
    qlab=cv2.cvtColor(q,cv2.COLOR_RGB2LAB).astype(np.float32)
    rlab=cv2.cvtColor(ref,cv2.COLOR_RGB2LAB).astype(np.float32)
    diff=np.abs(qlab-rlab)/100
    qsharp=cv2.GaussianBlur(qe.astype(np.float32),(15,15),3)
    rsharp=cv2.GaussianBlur(re.astype(np.float32),(15,15),3)
    maps=[rfg*(1-qfg),qfg*(1-rfg),rfg,qfg,re&~near_q,qe&~near_r,
          np.maximum(rsharp-qsharp,0),diff[:,:,0],diff[:,:,1],diff[:,:,2],np.full_like(qfg,confidence)]
    resized=cv2.resize(np.stack(maps,axis=-1)*visible[:,:,None],(40,40),interpolation=cv2.INTER_AREA)
    return np.moveaxis(resized,-1,0)

class Features:
    def __init__(self):
        self.encoder=prior.Encoder().cuda().eval()
        self.encoder.backbone.load_state_dict(torch.load(ROOT/"research/lego_mad_v2/weights/resnet18-f37072fd.pth",weights_only=True))

    @lru_cache(maxsize=196)
    def encode(self,path):
        cache=OLD/"cache"/("image-"+sha(path)+".pt")
        if cache.is_file():
            return torch.load(cache,map_location="cpu",weights_only=True)
        with Image.open(path) as im:
            return prior.encode_image(self.encoder,im,"cuda")

    def input(self,path,references):
        path=Path(path)
        refs=[Path(p) for p in references if Path(p)!=path]
        if not refs:
            raise ValueError("At least one separate complete reference is required")
        if all(p.is_relative_to(ROOT) for p in [path,*refs]):
            key=[path.relative_to(ROOT).as_posix(),[p.relative_to(ROOT).as_posix() for p in refs],3,sha(OLD/"core.py")]
            old=OLD/"cache"/("pair-"+hashlib.sha256(json.dumps(key).encode()).hexdigest()+".pt")
        else:
            old=None
        if old is not None and old.is_file():
            item=torch.load(old,map_location="cpu",weights_only=True)
            x,ids,box=item["x"],item["note"]["reference_indices"],item["box"]
        else:
            query=self.encode(path)
            x,note=prior.residual(query,[self.encode(p) for p in refs],3)
            ids,box=note["reference_indices"],query["box"]
        observation=visual(path)
        candidates=np.array([compare(observation,visual(refs[i])) for i in ids])
        local=torch.from_numpy(np.concatenate((candidates[0],np.median(candidates,axis=0)))).float()
        return torch.cat((x.float(),local)),box

class Segment(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(1,42,1,1))
        self.register_buffer("scale",torch.ones(1,42,1,1))
        self.layers=nn.Sequential(nn.Conv2d(42,32,1),nn.GroupNorm(4,32),nn.SiLU(),
             nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
             nn.Conv2d(32,16,3,padding=2,dilation=2),nn.SiLU(),nn.Conv2d(16,1,1))
        self.pool_weight=nn.Parameter(torch.zeros(3))

    def forward(self,x):
        logits=self.layers(((x-self.center)/self.scale).clamp(-6,6))
        values=logits.flatten(1).topk(64,1).values
        parts=torch.stack([values[:,:n].mean(1) for n in (4,16,64)],1)
        return (parts*self.pool_weight.softmax(0)).sum(1),logits

def score(image,reference_images,model_path=HERE/"model.pt",features=None):
    """Open-set ordinal score. Only registered parts with independent evidence can be named."""
    ck=torch.load(model_path,map_location="cpu",weights_only=True)
    network=Segment().eval().cuda()
    network.load_state_dict(ck["state"])
    x,box=(features or Features()).input(Path(image),[Path(p) for p in reference_images])
    with torch.inference_mode():
        score,mask=network(x[None].cuda())
    row,col=divmod(int(mask.flatten().argmax()),40)
    x0,y0,x1,y1=box
    return dict(score=float(score[0]),missing_candidate=float(score[0])>=ck["threshold"],
                peak=[(x0+(col+.5)*(x1-x0)/40)/320,(y0+(row+.5)*(y1-y0)/40)/320],
                specific_design_id=None,can_advance=False)
