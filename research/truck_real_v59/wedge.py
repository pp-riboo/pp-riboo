"""Part-specific observation using only the supplied error photographs."""
import argparse
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch import nn
from torch.nn import functional as F

from vision import HERE, PRIVATE, digest, encode, features, inside, read, write


class Wedge(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance=nn.Linear(768,1)
        self.site=nn.Linear(384,1)


def cut(im,b):
    return im.crop(tuple(round(v*s) for v,s in zip(b,(*im.size,*im.size))))


def brightness(im):
    rgb=np.asarray(im.convert("RGB"),dtype=np.float32)
    return float(((rgb.min(2)>92)&((rgb.max(2)-rgb.min(2))<43)).mean())


def picture(row):
    f=PRIVATE/row["file"]
    assert digest(f)==row["sha256"]
    with Image.open(f) as im:
        return im.convert("RGB")


def train():
    torch.manual_seed(5911)
    data={r["id"]:r for r in read(PRIVATE/"manifest.json")}
    labels=read(HERE/"wedge-review.json")["train"]
    inputs=[]
    gray={0:[],1:[]}
    sizes=[]
    for key,t,box in labels:
        im=picture(data[key])
        gray[t].append(brightness(cut(im,box)))
        sizes.append([box[2]-box[0],box[3]-box[1]])
        for mode in range(4):
            f=features(data[key],mode)
            appearance=encode(cut(im,box),mode)["global_feat"].to("cuda")
            inputs.append((appearance,t,f["patch"],inside(f["xy"],box)))
    x=torch.stack([r[0] for r in inputs])
    y=torch.tensor([r[1] for r in inputs],device="cuda",dtype=torch.float32)
    patches=torch.cat([r[2] for r in inputs])
    targets=torch.cat([r[3] for r in inputs]).float()
    weights=[]
    for _,_,_,mask in inputs:
        assert mask.any() and not mask.all()
        weights.append(torch.where(mask,.5/mask.sum(),.5/(~mask).sum()))
    weights=torch.cat(weights)/len(inputs)
    model=Wedge().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.03)
    for _ in range(75):
        scores=8*model.appearance(x).flatten()
        loc=F.binary_cross_entropy_with_logits(10*model.site(patches).flatten(),targets,weight=weights,reduction="sum")
        loss=F.binary_cross_entropy_with_logits(scores,y)+loc
        opt.zero_grad()
        loss.backward()
        opt.step()
    state=PRIVATE/"wedge.pt"
    torch.save(model.state_dict(),state)
    write(PRIVATE/"wedge-freeze.json",dict(weights=digest(state),recipe=digest(HERE/"wedge-review.json"),
          implementation=digest(HERE/"wedge.py"),encoder=digest(HERE/"vision.py"),
          train_ids=[i[0] for i in labels],steps=75,trainable=sum(p.numel() for p in model.parameters()),
          typical_size=np.median(np.asarray(sizes),axis=0).tolist(),
          brightness_threshold=float(.5*(np.mean(gray[1])+np.mean(gray[0]))),gpu=torch.cuda.get_device_name()))


def load():
    lock=read(PRIVATE/"wedge-freeze.json")
    assert lock["weights"]==digest(PRIVATE/"wedge.pt") and lock["implementation"]==digest(HERE/"wedge.py")
    assert lock["encoder"]==digest(HERE/"vision.py") and lock["recipe"]==digest(HERE/"wedge-review.json")
    net=Wedge().cuda().eval()
    net.load_state_dict(torch.load(PRIVATE/"wedge.pt",map_location="cuda",weights_only=True))
    return net,lock


@torch.inference_mode()
def auto_site(im,feat,model,lock):
    xy=feat["xy"][model.site(feat["patch"]).flatten().argmax()].tolist()
    w,h=lock["typical_size"]
    x=float(np.clip(xy[0]-w/2,0,1-w))
    y=float(np.clip(xy[1]-h/2,0,1-h))
    b=[x,y,x+w,y+h]
    score=float(8*model.appearance(encode(cut(im,b))["global_feat"].cuda()).item())
    return dict(center=xy,box=b,visible_candidate=score>=0,logit=score)


@torch.inference_mode()
def assess():
    data={r["id"]:r for r in read(PRIVATE/"manifest.json")}
    tests=read(HERE/"wedge-review.json")["test"]
    net,lock=load()
    assert not set(lock["train_ids"]) & {r[0] for r in tests}
    result=[]
    totals=Counter()
    canvas=Image.new("RGB",(840,635),"#f6f6f3")
    for i,(key,target,b) in enumerate(tests):
        im=picture(data[key])
        f=features(data[key])
        automatic=auto_site(im,f,net,lock)
        local=cut(im,b)
        score=float(8*net.appearance(encode(local)["global_feat"].cuda()).item())
        gray=brightness(local)>=lock["brightness_threshold"]
        correct_site=bool(inside(f["xy"].new_tensor([automatic["center"]]),b)[0])
        correct_state=automatic["visible_candidate"]==bool(target)
        totals["marked_brightness"]+=gray==bool(target)
        totals["marked_model"]+=(score>=0)==bool(target)
        totals["auto_presence_only"]+=correct_state
        totals["auto_correct_site"]+=correct_site
        totals["auto_site_and_presence"]+=correct_site and correct_state
        result.append(dict(id=key,review_visible=bool(target),review_box=b,site_correct=correct_site,
                           marked_logit=score,marked_visible=score>=0,brightness_visible=bool(gray),automatic=automatic))
        im=ImageOps.contain(im,(395,235)); w,h=im.size
        draw=ImageDraw.Draw(im)
        draw.rectangle((b[0]*w,b[1]*h,b[2]*w,b[3]*h),outline="#2bda92",width=3)
        x,y=automatic["center"]; x*=w;y*=h
        draw.line((x-7,y,x+7,y),fill="#ffad21",width=3);draw.line((x,y-7,x,y+7),fill="#ffad21",width=3)
        cx=i%2*420; cy=i//2*290
        canvas.paste(im,(cx+(420-w)//2,cy+9+(235-h)//2))
        caption=f"{key}  |  reviewed: {'visible' if target else 'bare'}  |  auto: {'visible' if automatic['visible_candidate'] else 'bare'}"
        ImageDraw.Draw(canvas).text((cx+12,cy+254),caption,fill="#222222")
    ImageDraw.Draw(canvas).text((12,591),"Green: reviewed site. Orange: automatically selected site. Scores describe the wedge only.",fill="#222222")
    canvas.save(PRIVATE/"step11-real-test.jpg",quality=91)
    write(PRIVATE/"wedge-results.json",dict(n=len(result),counts=dict(totals),rows=result,weights=lock["weights"]))
    print("test",dict(totals),"of",len(result))
    for r in result: print(r["id"],r["review_visible"],r["marked_visible"],r["automatic"]["visible_candidate"],r["site_correct"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","assess"))
    a=p.parse_args()
    if a.action=="train":
        train()
    else:
        assess()
