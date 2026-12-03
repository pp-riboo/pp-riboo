"""Research classifier for a single physical part crop and an explicit unknown class."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

HERE=Path(__file__).resolve().parent
SIZE=160

def prep(rgb):
    rgb=np.asarray(rgb.convert("RGB") if isinstance(rgb,Image.Image) else rgb)
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or min(rgb.shape[:2])<4:
        raise ValueError("Expected one RGB uint8 part crop")
    h,w=rgb.shape[:2]
    scale=min(1,360/max(w,h))
    if scale<1:rgb=cv2.resize(rgb,(max(4,round(w*scale)),max(4,round(h*scale))),interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype("float32")
    border=np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])
    delta=np.linalg.norm(lab-np.median(border,axis=0),axis=2).clip(0,255).astype("uint8")
    cut,_=cv2.threshold(delta,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask=(delta>max(9,min(40,cut))).astype("uint8")
    n,_,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    if n>1:
        x,y,bw,bh,area=stats[1+np.argmax(stats[1:,4])]
        if area>=.028*mask.size and min(bw,bh)>=5:
            padx=max(2,round(.05*bw));pady=max(2,round(.05*bh))
            rgb=rgb[max(0,y-pady):y+bh+pady,max(0,x-padx):x+bw+padx]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    side=(SIZE-14)/max(w,h)
    sw,sh=max(1,round(w*side)),max(1,round(h*side))
    tile=cv2.resize(gray,(sw,sh),interpolation=cv2.INTER_AREA if side<1 else cv2.INTER_LINEAR)
    border=np.concatenate([tile[0],tile[-1],tile[:,0],tile[:,-1]])
    result=np.full((SIZE,SIZE),np.median(border),np.uint8)
    x,y=(SIZE-sw)//2,(SIZE-sh)//2
    result[y:y+sh,x:x+sw]=tile
    return torch.from_numpy(result)

class PartNet(nn.Module):
    def __init__(self,outputs,*,pretrain=False):
        super().__init__()
        base=mobilenet_v3_small(weights=None)
        if pretrain:
            path=HERE.parent/"torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth"
            if not hashlib.sha256(path.read_bytes()).hexdigest().startswith("047dcff4"):
                raise ValueError("ImageNet initialization mismatch")
            base.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.features=base.features
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(576*4,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.18),nn.Linear(192,outputs))

    def forward(self,z):
        x=self.features(z.expand(-1,3,-1,-1))
        return self.head(F.adaptive_avg_pool2d(x,(2,2)))

def normalize(batch):
    return (batch.float().unsqueeze(1)/255-.45)/.225

def multiview(net,batch):
    x=normalize(batch)
    return torch.stack([net(torch.rot90(x,k,(-2,-1))) for k in range(4)]).mean(0)

def decide(logits,ids,gate):
    pr=logits.softmax(-1)
    if pr.shape[1]>len(ids)+1:
        pr=torch.cat((pr[:,:len(ids)],pr[:,len(ids):].sum(-1,keepdim=True)),1)
    val,idx=pr.topk(2,-1)
    out=[]
    for scores,tops in zip(val.tolist(),idx.tolist()):
        top=ids[tops[0]] if tops[0]<len(ids) else None
        margin=scores[0]-scores[1]
        obs=top if top and scores[0]>=gate["prob"] and margin>=gate["margin"] else None
        out.append(dict(top_design=top,observed_design=obs,probability=scores[0],margin=margin))
    return out

class PartRecognizer:
    def __init__(self):
        import json
        locked=json.loads((HERE/"release.json").read_text("utf-8"))
        model_file=HERE/locked["weights"]
        if hashlib.sha256(model_file.read_bytes()).hexdigest()!=locked["model_sha256"]:
            raise ValueError("Frozen part model mismatch")
        self.ids=locked["catalog"]
        self.gate=locked["gate"]
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.net=PartNet(locked["outputs"]).to(self.device)
        self.net.load_state_dict(torch.load(model_file,map_location=self.device,weights_only=True))
        self.net.eval()

    @torch.inference_mode()
    def predict(self,rgb):
        return self.predict_many([rgb])[0]

    @torch.inference_mode()
    def predict_many(self,rgbs):
        predictions=[]
        for i in range(0,len(rgbs),24):
            batch=torch.stack([prep(rgb) for rgb in rgbs[i:i+24]]).to(self.device)
            predictions+=decide(multiview(self.net,batch),self.ids,self.gate)
        return predictions
