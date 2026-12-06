"""Fit the 31146 front-of-box candidate classifier. No OCR or test labels in fitting."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

W, H, HIDDEN = 20, 15, 32
ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "unity/Assets/Yaneodo/Resources/Box31146.bytes"

def rgb(path):
    with Image.open(path) as image:
        image.thumbnail((700, 700))
        base = Image.new("RGBA", image.size, "white")
        base.alpha_composite(image.convert("RGBA"))
        return np.array(base.convert("RGB"))

def digest(key):
    return hashlib.sha256(str(key).encode()).hexdigest()

def sources(folder, previous):
    packs = {p.stem[-5:]:rgb(p) for p in sorted(folder.glob("box-bl-?????.png")) if p.stem[-5:].isdigit()}
    target = [rgb(folder/"box31146.jpg"), packs.pop("31146")]
    ids = sorted(packs,key=digest)
    roles = {k:("test" if i<9 else "dev" if i<16 else "train") for i,k in enumerate(ids)}
    sets = {k:[] for k in ("train","dev","test")}
    for key,role in roles.items():
        sets[role].append((key,packs[key]))
        item = folder/f"box-brickset-{key}.jpg"
        if item.exists():sets[role].append((key+" assembled",rgb(item)))
    rows=json.loads((previous/"photos.json").read_text())
    for role in sets:
        for row in [r for r in rows if r["split"]==role][:18]:
            sets[role].append(("part "+row["part"],rgb(previous/"real"/(row["id"]+".png"))))
    return target, sets, roles

def augment(img,rng):
    src=np.float32([[0,0],[1,0],[1,1],[0,1]])
    scale=rng.uniform(.62,1.14)
    dst=(src-.5)*scale+.5+rng.uniform(-.09,.09,(1,2))+rng.uniform(-.085,.085,(4,2))
    h,w=img.shape[:2]
    matrix=cv2.getPerspectiveTransform(src*np.float32([w-1,h-1]),np.float32(dst*[100,75]))
    out=cv2.warpPerspective(img,matrix,(100,75),borderValue=tuple(map(float,rng.integers(20,248,3))))
    if rng.random()<.35:
        x,y=rng.integers([0,0],[87,62]);out[y:y+10,x:x+13]=rng.integers(0,255,3)
    return np.clip(out*rng.uniform(.65,1.25)*rng.uniform(.86,1.14,(1,1,3))+rng.uniform(-22,22),0,255).astype(np.uint8)

def crops(img):
    h,w=img.shape[:2]
    yield img
    for scale,x,y in ((.95,.5,.5),(.74,.5,.5),(.74,.15,.25),(.74,.85,.25),(.74,.15,.75),(.74,.85,.75)):
        cw=max(1,min(w,int(h*4/3))*scale);ch=max(1,min(h,int(w*3/4))*scale)
        l,t=int((w-cw)*x),int((h-ch)*y)
        yield img[t:t+max(1,int(ch)),l:l+max(1,int(cw))]

def features(img):
    h,w=img.shape[:2]
    ix=np.minimum(((np.arange(W*4)+.5)*w/(W*4)).astype(int),w-1)
    iy=np.minimum(((np.arange(H*4)+.5)*h/(H*4)).astype(int),h-1)
    tile=img[iy[:,None],ix].reshape(H,4,W,4,3).mean((1,3)).astype("float32")/255
    return (tile-tile.mean())/max(.08,tile.std())

def network():
    return nn.Sequential(nn.Flatten(),nn.Linear(W*H*3,HIDDEN),nn.ReLU(),nn.Linear(HIDDEN,1)).cuda()

def scores(model,images):
    with torch.inference_mode():
        return [float(model(torch.tensor(np.stack([features(c) for c in crops(im)]),device="cuda")).max()) for im in images]

def run(args):
    target,sets,roles=sources(args.data,args.previous)
    rng=np.random.default_rng(31146)
    if args.mode=="train":
        torch.manual_seed(31146)
        model=network()
        neg=[im for _,im in sets["train"]]
        samples=[];labels=[]
        for i in range(8192):
            positive=i%2==0
            pool=target if positive else neg
            img=augment(pool[rng.integers(len(pool))],rng)
            if not positive and i%13==1:
                img[:]=rng.integers(0,256,3)
            samples.append(features(img));labels.append(float(positive))
        x=torch.tensor(np.stack(samples),device="cuda");y=torch.tensor(labels,device="cuda")
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.015)
        for epoch in range(8):
            for ids in torch.randperm(len(y),device="cuda").split(128):
                loss=nn.functional.binary_cross_entropy_with_logits(model(x[ids])[:,0],y[ids])
                opt.zero_grad();loss.backward();opt.step()
        neg_dev=[im for _,im in sets["dev"]]
        dev_neg=scores(model,neg_dev+[augment(neg_dev[i%len(neg_dev)],rng) for i in range(120)])
        dev_pos=scores(model,[augment(target[i%len(target)],rng) for i in range(120)])
        threshold=max(3.,max(dev_neg)+.5)
        assert sum(v>=threshold for v in dev_pos)>=90
        weights=b"".join(p.detach().cpu().numpy().astype("<f4").tobytes() for p in model.parameters())
        MODEL.write_bytes(b"BOX1"+struct.pack("<f",threshold)+weights)
        print("trained",len(samples),"dev positives",sum(v>=threshold for v in dev_pos),"/120; negative",0,"/",len(dev_neg),"threshold",threshold)
        return
    payload=MODEL.read_bytes()
    threshold=struct.unpack_from("<f",payload,4)[0]
    model=network();offset=8
    with torch.no_grad():
        for param in model.parameters():
            a=np.frombuffer(payload,dtype="<f4",count=param.numel(),offset=offset).copy()
            param.copy_(torch.tensor(a).view_as(param));offset+=a.nbytes
    tests=sets["test"]
    pos=[rgb(args.data/f"box-holdout-{i:02}.jpg") for i in [1,2]]
    print("Locked model",hashlib.sha256(payload).hexdigest(),"split",roles)
    print("Independent review back/front",scores(model,pos),"threshold",threshold)
    print("negative accepts",[(k,round(s,2)) for (k,_),s in zip(tests,scores(model,[im for _,im in tests])) if s>=threshold],"of",len(tests))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["train","test"]);p.add_argument("data",type=Path);p.add_argument("previous",type=Path)
    run(p.parse_args())
