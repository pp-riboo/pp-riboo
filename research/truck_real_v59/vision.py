"""Local cross-view error-example retrieval and optional marked-example localization."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from intake import HERE, PRIVATE

sys.path.insert(0,str(HERE.parent/"part_shape58"))
from recognizer import foundation

SIDE = 336
GRID = SIDE//14


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def write(p, data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case(row):
    return row["id"].rsplit("-v",1)[0]


@lru_cache(maxsize=1)
def encoder():
    return foundation("cuda").eval()


@torch.inference_mode()
def encode(image,mode=0):
    if mode%2:
        image = ImageOps.mirror(image)
    if mode>=2:
        image=ImageEnhance.Color(image).enhance(.45)
        image=ImageEnhance.Contrast(image).enhance(.88)
    tile=ImageOps.contain(image,(SIDE-10,SIDE-10),Image.Resampling.LANCZOS)
    x,y=(SIDE-tile.width)//2,(SIDE-tile.height)//2
    frame=Image.new("RGB",(SIDE,SIDE),(167,167,167))
    frame.paste(tile,(x,y))
    rgb=torch.from_numpy(np.asarray(frame).copy()).permute(2,0,1).cuda().float()/255
    mean=rgb.new_tensor([.485,.456,.406])[:,None,None]
    std=rgb.new_tensor([.229,.224,.225])[:,None,None]
    out=encoder().forward_features(((rgb-mean)/std)[None])
    patch=F.normalize(out["x_norm_patchtokens"][0],dim=-1)
    axis=(torch.arange(GRID,device="cuda")+.5)*14
    yy,xx=torch.meshgrid(axis,axis,indexing="ij")
    coords=torch.stack(((xx-x)/tile.width,(yy-y)/tile.height),-1).reshape(-1,2)
    if mode%2:
        coords[:,0]=1-coords[:,0]
    keep=((coords>=0)&(coords<1)).all(1)
    patch,coords=patch[keep],coords[keep]
    desc=torch.cat((F.normalize(out["x_norm_clstoken"][0],dim=0),
                    F.normalize(patch.mean(0),dim=0)))/2**.5
    return dict(global_feat=desc.cpu(),patch=patch.cpu(),xy=coords.cpu())


def features(row,mode=0):
    p = PRIVATE/row["file"]
    cache=PRIVATE/"features"
    cache.mkdir(exist_ok=True)
    key=digest(HERE/"vision.py")[:12]
    file=cache/(row["sha256"]+"-"+key+f"-{mode}.pt")
    if not file.exists():
        assert digest(p)==row["sha256"]
        with Image.open(p) as im:
            item=encode(im.convert("RGB"),mode)
        torch.save(item,file)
    return torch.load(file,map_location="cuda",weights_only=True)


class ErrorExamples(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_down=nn.Linear(768,64,bias=False)
        self.image_up=nn.Linear(64,768,bias=False)
        self.patch_down=nn.Linear(384,48,bias=False)
        self.patch_up=nn.Linear(48,384,bias=False)
        self.region=nn.Linear(384,1)
        nn.init.zeros_(self.image_up.weight)
        nn.init.zeros_(self.patch_up.weight)

    def image_code(self,x):
        return F.normalize(x+self.image_up(self.image_down(x)),dim=-1)

    def patch_code(self,x):
        return F.normalize(x+self.patch_up(self.patch_down(x)),dim=-1)


def inside(xy,box):
    lo=xy.new_tensor(box[:2])
    hi=xy.new_tensor(box[2:])
    return ((xy>=lo)&(xy<=hi)).all(-1)


def match_patch(ref,box,query,net=None):
    left,right=ref["patch"],query["patch"]
    if net:
        left,right=net.patch_code(left),net.patch_code(right)
    in_box=inside(ref["xy"],box)
    if not in_box.any():
        raise ValueError("Reference box is too small to cover a patch")
    scores=right@left[in_box].T
    return scores.topk(min(3,scores.shape[1]),dim=1).values.mean(1)


def load_frozen():
    lock=read(PRIVATE/"freeze.json")
    if digest(PRIVATE/"model.pt")!=lock["weights"] or digest(HERE/"vision.py")!=lock["code"]["vision.py"]:
        raise ValueError("Model or inference code changed")
    model=ErrorExamples().cuda().eval()
    model.load_state_dict(torch.load(PRIVATE/"model.pt",map_location="cuda",weights_only=True))
    return model
