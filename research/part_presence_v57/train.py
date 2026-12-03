"""Fit a reference-conditioned verifier on photographs of actual brick removal events."""
import hashlib
import json

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import affine
from collect_reference import HERE, RESEARCH, crop, read

SIZE = 48
EPOCHS = 60


def tensor(image):
    rgb=np.asarray(image.convert("RGB").resize((SIZE,SIZE),Image.Resampling.BILINEAR)).copy()
    return torch.from_numpy(rgb).permute(2,0,1).float()/255


def inputs(rows):
    photos=[[],[]]
    labels=[]
    events=[]
    for r in rows:
        files=(("reference","ref_sha256"),("negative","negative_sha256"),("positive","positive_sha256"))
        for k,h in files:
            if hashlib.sha256((RESEARCH/r[k]).read_bytes()).hexdigest()!=r[h]:
                raise ValueError("Input image checksum changed")
        with Image.open(RESEARCH/r["reference"]) as im:
            reference=tensor(im)
        for key,box,label in (("positive","bbox",0),("negative","negative_bbox",1)):
            with Image.open(RESEARCH/r[key]) as im:
                candidate=tensor(crop(im,r[box]))
            photos[0].append(reference)
            photos[1].append(candidate)
            labels.append(label)
            events.append(r["id"])
    return *(torch.stack(p).cuda() for p in photos),torch.tensor(labels,dtype=torch.float32,device="cuda"),events


class SlotVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.compare=nn.Sequential(nn.Conv2d(9,24,5,stride=2,padding=2),nn.GroupNorm(4,24),nn.SiLU(),
                                   nn.Conv2d(24,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                                   nn.Conv2d(32,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                                   nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.decision=nn.Sequential(nn.Linear(38,20),nn.SiLU(),nn.Linear(20,1))

    def forward(self,ref,query):
        delta=(ref-query).abs()
        features=self.compare(torch.cat((ref,query,delta),dim=1))
        reduced=F.avg_pool2d(ref,8)-F.avg_pool2d(query,8)
        values=torch.cat((features,delta.mean((2,3)),reduced.abs().mean((2,3))),dim=1)
        return self.decision(values).flatten()


def metric(scores,labels,t):
    decision=scores>=t
    return dict(missing_found=int((decision & (labels==1)).sum()),missing_total=int((labels==1).sum()),
                present_false_alarm=int((decision & (labels==0)).sum()),present_total=int((labels==0).sum()))


def calibrate(scores,labels):
    # The fixed search includes "no alarm" and all distinct development score boundaries.
    thresholds=sorted(set(scores.tolist()))
    thresholds.append(1.000001)
    def quality(t):
        m=metric(scores,labels,t)
        return (m["missing_found"]/m["missing_total"]-m["present_false_alarm"]/m["present_total"],
                -m["present_false_alarm"],t)
    return max(thresholds,key=quality)


def random_appearance(images,rng):
    out=[]
    for item in images:
        view=affine(item,float(rng.uniform(-18,18)),rng.integers(-4,5,size=2).tolist(),
                    float(rng.uniform(.88,1.12)),[0.,0.],interpolation=InterpolationMode.BILINEAR,
                    fill=item.mean((1,2)).tolist())
        gain=torch.tensor(rng.uniform(.88,1.12,(3,1,1)),device=item.device,dtype=item.dtype)
        out.append((view*gain+float(rng.uniform(-.07,.07))).clamp(0,1))
    return torch.stack(out)


def photo_difference(a,b):
    return (a-b).abs().mean((1,2,3))


def main():
    torch.manual_seed(5703)
    rng=np.random.default_rng(5703)
    records=[r for r in read(HERE/"episodes.json") if "reference" in r]
    splits={s:[r for r in records if r["split"]==s] for s in ("train","dev","holdout")}
    for sa,sb in (("train","dev"),("train","holdout"),("dev","holdout")):
        assert {r["group"] for r in splits[sa]}.isdisjoint({r["group"] for r in splits[sb]})
    train_a,train_b,train_y,_=inputs(splits["train"])
    dev_a,dev_b,dev_y,_=inputs(splits["dev"])
    net=SlotVerifier().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    losses=[]
    for epoch in range(EPOCHS):
        for batch in torch.randperm(len(train_y),device="cuda").split(16):
            a=random_appearance(train_a[batch],rng)
            b=random_appearance(train_b[batch],rng)
            loss=F.binary_cross_entropy_with_logits(net(a,b),train_y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(float(loss.detach()))
    net.eval()
    with torch.inference_mode():
        t=calibrate(net(dev_a,dev_b).sigmoid(),dev_y)
        base_t=calibrate(photo_difference(dev_a,dev_b),dev_y)
        torch.save({"state":net.state_dict(),"missing_cutoff":t},HERE/"model.pt")
        frozen=dict(epochs=EPOCHS,seed=5703,parameters=sum(p.numel() for p in net.parameters()),
                    GPU=torch.cuda.get_device_name(),real_training_events=len(splits["train"]),
                    optimizer_steps=EPOCHS*((len(train_y)+15)//16),last_batch_loss=losses[-1],
                    cutoff=t,baseline_cutoff=base_t,
                    weights_sha256=hashlib.sha256((HERE/"model.pt").read_bytes()).hexdigest())
        (HERE/"frozen.json").write_text(json.dumps(frozen,indent=2),encoding="utf-8")
        out={}
        for s in ("dev","holdout"):
            a,b,y,ids=inputs(splits[s])
            probability=net(a,b).sigmoid()
            raw=photo_difference(a,b)
            out[s]=dict(events=len(splits[s]),stations=len({v["group"] for v in splits[s]}),
                        fitted=metric(probability,y,t),pixel_difference=metric(raw,y,base_t),
                        rows=[dict(event=k,missing=bool(label),score=float(p),pixel_distance=float(d))
                              for k,label,p,d in zip(ids,y,probability,raw)])
        (HERE/"results.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
        print(json.dumps({"frozen":frozen,"results":{s:{k:v for k,v in m.items() if k!="rows"} for s,m in out.items()}}))


if __name__=="__main__":
    main()
