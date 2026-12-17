"""Train and evaluate a grouped-image 31146 box classifier. Test runs never modify weights."""
import argparse
from pathlib import Path
import hashlib
import json
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import train_box_front as old

def read_model(file):
    raw=file.read_bytes()
    assert raw[:4]==b"BOX1"
    net=old.network()
    offset=8
    with torch.no_grad():
        for parameter in net.parameters():
            data=np.frombuffer(raw,dtype="<f4",count=parameter.numel(),offset=offset).copy()
            parameter.copy_(torch.tensor(data).reshape_as(parameter))
            offset+=data.nbytes
    assert offset==len(raw)
    return net,struct.unpack_from("<f",raw,4)[0]

def mask(im):
    h,w=im.shape[:2]
    out=im.copy()
    out[int(.10*h):int(.65*h),:int(.34*w)]=np.median(im.reshape(-1,3)[::32],axis=0)
    return out

def shots(folder,split,role):
    rows=[]
    for line in split.read_text(encoding="utf-8-sig").splitlines():
        if not line or line.startswith("#"):continue
        group,sku,code=line.split()
        if group==role:rows.append((sku,code,old.rgb(folder/(code+".jpg"))))
    return rows

def data_bag(im):
    return np.stack([old.features(c) for c in old.crops(im)])

def predict(net,imgs):
    return np.array(old.scores(net,imgs))

def unique_paths(args):
    assert args.output.resolve()!=old.MODEL.resolve(), "Use a research output file before promotion."

def fit(args):
    unique_paths(args)
    torch.manual_seed(4602)
    rng=np.random.default_rng(4602)
    target,sets,_=old.sources(args.catalog,args.parts)
    train=shots(args.photos,args.split,"train")
    dev=shots(args.photos,args.split,"dev")
    positives=target+[im for sku,_,im in train if sku=="31146"]
    # Keep new validation/test product families out of the catalogue training pool.
    excluded={"31134","31128","31140","31147"}
    negatives=[im for label,im in sets["train"] if label.split()[0] not in excluded]
    real_neg=[im for sku,_,im in train if sku!="31146"]
    bags=[];labels=[]
    for i in range(4800):
        pos=i%2==0
        pool=positives if pos else (real_neg if rng.random()<.5 else negatives)
        im=pool[rng.integers(len(pool))]
        if rng.random()<.45:im=mask(im)
        im=old.augment(im,rng)
        if not pos and rng.random()<.1:im[:]=rng.integers(0,255,3)
        bags.append(data_bag(im));labels.append(int(pos))
    bags=torch.tensor(np.stack(bags),device="cuda").flatten(2)
    truth=torch.tensor(labels,dtype=torch.float32,device="cuda")
    net=old.network()
    opt=torch.optim.AdamW(net.parameters(),lr=.00075,weight_decay=.02)
    devneg=[i for _,i in sets["dev"]]+[im for s,_,im in dev if s!="31146"]
    devneg+= [mask(im) for s,_,im in dev if s!="31146"]
    devneg+= [old.augment(devneg[i%len(devneg)],rng) for i in range(100)]
    realpos=[i for s,_,i in dev if s=="31146"]; realpos+=list(map(mask,realpos))
    devpos=[old.augment(positives[i%len(positives)],rng) for i in range(120)]
    candidates=[]
    for epoch in range(12):
        for idx in torch.randperm(len(truth),device="cuda").split(96):
            x=bags[idx];y=truth[idx]
            # Project most hidden units onto luminance. The exported model uses the same input tensor.
            w=net[1].weight.view(32,-1,3)
            mono=w[:24].mean(2,keepdim=True).expand(-1,-1,3)
            weights=torch.cat((mono,w[24:])).reshape_as(net[1].weight)
            scores=net[3](F.relu(F.linear(x,weights,net[1].bias))).squeeze(-1)
            top=scores.max(dim=1).values
            # Optimize the same most-confident region used on device; also train the whole-image view.
            loss=.75*F.binary_cross_entropy_with_logits(top,y)+.25*F.binary_cross_entropy_with_logits(scores[:,0],y)
            opt.zero_grad();loss.backward();opt.step()
        if epoch not in (3,7,11):continue
        with torch.no_grad():
            first,rest=w[:24].mean(2,keepdim=True).expand(-1,-1,3),w[24:]
            projected=torch.cat((first,rest)).reshape_as(net[1].weight)
            net[1].weight.copy_(projected.clone())
        neg=predict(net,devneg);threshold=max(1.,float(neg.max())+.25)
        a=int((predict(net,realpos)>=threshold).sum());b=int((predict(net,devpos)>=threshold).sum())
        raw=b"BOX1"+struct.pack("<f",threshold)+b"".join(p.detach().cpu().numpy().astype("<f4").tobytes() for p in net.parameters())
        candidates.append(((a,b),epoch+1,raw))
    key,epoch,raw=max(candidates,key=lambda c:c[0])
    args.output.write_bytes(raw)
    print("dev real hits",key[0],"/",len(realpos),"synthetic",key[1],"/120 epoch",epoch,"CUDA",torch.cuda.is_available(),"sha256",hashlib.sha256(raw).hexdigest())

def evaluate(args):
    models=[read_model(path) for path in (args.baseline,args.output)]
    rows=shots(args.photos,args.split,"test")
    _,catalog,_=old.sources(args.catalog,args.parts)
    cases=[]
    for sku,code,im in rows:
        for mode,img in (("original",im),("masked",mask(im))):
            cases.append((mode,sku,code,img))
    cases.extend(("legacy","other",key,im) for key,im in catalog["test"])
    cases.append(("old-front","31146","review",mask(old.rgb(args.catalog/"box-holdout-02.jpg"))))
    results=[]
    for group,sku,key,im in cases:
        results.append(dict(group=group,sku=sku,id=key,decisions=[bool(predict(net,[im])[0]>=threshold) for net,threshold in models]))
    for group in sorted(set(r["group"] for r in results)):
        for truth in (True,False):
            rr=[r for r in results if r["group"]==group and (r["sku"]=="31146")==truth]
            if rr:print(group,"pos" if truth else "neg","n",len(rr),"recommended old/new",np.sum([r["decisions"] for r in rr],axis=0).tolist())
    args.output.with_suffix(".scores.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("fit","test"))
    for k in ("catalog","parts","photos","split","baseline","output"):p.add_argument(k,type=Path)
    opts=p.parse_args()
    (fit if opts.mode=="fit" else evaluate)(opts)
