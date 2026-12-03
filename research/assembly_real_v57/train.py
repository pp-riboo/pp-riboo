"""Supervised comparison of a photographed assembly with complete reference views."""
import argparse
from collections import Counter
import random
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from model import HERE, ROOT, OLD, Features, Segment, read, write, sha

SEED=5713
cv2.setNumThreads(1)
torch.set_num_threads(2)

def manifest():
    rows=[{k:r[k] for k in ("image","references","label","mask","split","category","sha256")}
          for r in read(OLD/"records.json") if r["source"]=="public_real_MAD"]
    groups={}
    hashes={}
    for r in rows:
        split=r["split"]
        assert groups.setdefault(r["category"],split)==split
        assert sha(ROOT/r["image"])==r["sha256"]
        for p in [r["image"],*r["references"]]:
            h=sha(ROOT/p)
            assert hashes.setdefault(h,split)==split
        if r["label"]:
            assert (ROOT/r["mask"]).is_file()
    write(HERE/"manifest.json",rows)
    write(HERE/"protocol.json",dict(split=groups,cross_split_identical_sources=0,seed=SEED,
        parents=dict(v29_frozen=sha(OLD/"results/frozen.json"),records=sha(OLD/"records.json")),
        arms=["physical_assemblies","also_slot_removal"],optimizer="AdamW, eight balanced real assembly examples per class per update. The auxiliary arm adds four real slot removals and four present examples.",
        auxiliary="24 device-station-grouped physical slot removals from the v56 train split only; place-level box supervision; before-photo perturbation is the reference, same shared reference for absent and present. Auxiliary examples are not assembly anomalies.",
        epochs=30,updates_per_epoch=16,select="Development only, image F2 with FPR<=0.20. Among ties, prefer correct peak on true missing region, then precision and fewer alarms. Compare both frozen methods without altering results.",
        historical_test="Pig and Elephant are held from both training and development in this run. Historical evaluation pictures already reported by earlier versions. Held classes have complete-only reference views.",
        additional_test="Pinned unseen PIXIE frames: preselect by name, use canonical assembled CAD renders only, no test poses/masks/incorrect geometry. State labels include mistakes other than missing. External image warning rate is not missing recall.",
        design_id_labels=False,trainable="Spatial and image decision weights only, fixed ImageNet ResNet18. No render or test-only reference in gradient updates.",
        sources={"PAD":"https://github.com/EricLee0224/PAD","PIXIE":"https://github.com/ZEISS/PIXIE-dataset","auxiliary":"../category_v56_pairs/attribution.json"}))

def mask_tensor(path,box):
    if not path:
        return torch.zeros(1,40,40)
    with Image.open(path) as im:
        mask=np.asarray(im.convert("L").resize((320,320),Image.Resampling.NEAREST))>0
    x,y,X,Y=box
    return F.adaptive_max_pool2d(torch.tensor(mask[y:Y,x:X].copy()).float()[None,None],(40,40))[0]

def dataset(split,features):
    if split=="test":
        assert (HERE/"frozen.json").is_file()
    rows=[r for r in read(HERE/"manifest.json") if r["split"]==split]
    x,m,boxes=[],[],[]
    for r in rows:
        xx,box=features.input(ROOT/r["image"],[ROOT/p for p in r["references"]])
        x.append(xx); boxes.append(box)
        m.append(mask_tensor(ROOT/r["mask"] if r["mask"] else None,box))
    return dict(x=torch.stack(x).cuda(),m=torch.stack(m).cuda(),
                y=torch.tensor([r["label"] for r in rows],dtype=torch.float32).cuda(),rows=rows,boxes=boxes)

def auxiliary(features):
    rows=[r for r in read(HERE.parent/"category_v56_pairs/manifest.json")["rows"] if r["split"]=="train"]
    a=HERE/"auxiliary";a.mkdir(exist_ok=True)
    x,m,y=[],[],[]
    for r in rows:
        with Image.open(HERE.parent/r["positive"]) as before, Image.open(HERE.parent/r["negative"]) as after:
            w,h=before.size
            left,top,right,bottom=np.asarray(r["bbox"])*[w,h,w,h]
            size=max(right-left,bottom-top)*2.2
            cx,cy=(left+right)/2,(top+bottom)/2
            crop=(max(0,int(cx-size/2)),max(0,int(cy-size/2)),min(w,int(cx+size/2)),min(h,int(cy+size/2)))
            p,q=a/(r["id"]+"-present.png"),a/(r["id"]+"-absent.png")
            before.convert("RGB").crop(crop).save(p); after.convert("RGB").crop(crop).save(q)
            ref=a/(r["id"]+"-reference.jpg")
            before.convert("RGB").crop(crop).rotate(4,resample=Image.Resampling.BILINEAR,fillcolor=(190,190,190)).save(ref,quality=85)
            mask=np.zeros((crop[3]-crop[1],crop[2]-crop[0]),np.uint8)
            mask[int(top)-crop[1]:int(bottom)-crop[1],int(left)-crop[0]:int(right)-crop[0]]=255
            maskpath=a/(r["id"]+"-slot.png")
            Image.fromarray(mask).save(maskpath)
        for path,label in [(p,0),(q,1)]:
            xx,box=features.input(path,[ref])
            x.append(xx);y.append(label);m.append(mask_tensor(maskpath if label else None,box))
    return dict(x=torch.stack(x).cuda(),m=torch.stack(m).cuda(),y=torch.tensor(y).float().cuda())

@torch.no_grad()
def predict(net,x):
    net.eval()
    raw=[net(chunk) for chunk in x.split(24)]
    return torch.cat([r[0] for r in raw]).cpu().numpy(),torch.cat([r[1] for r in raw]).cpu().numpy()[:,0]

def metrics(y,score,t):
    y=np.asarray(y,dtype=bool);score=np.asarray(score);p=score>=t
    tp=int((y&p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());tn=int((~y&~p).sum())
    pos,neg=score[y],score[~y]
    return dict(hits=tp,missing=tp+fn,false_alarms=fp,normal=tn+fp,
                f2=5*tp/max(1,5*tp+4*fn+fp),precision=tp/max(1,tp+fp),
                fpr=fp/max(1,fp+tn),
                auc=float((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()) if len(pos) and len(neg) else None)

def locations(mask,truth,y,score,threshold):
    positive=np.where(y)[0]
    pred=mask>=0
    gt=truth.astype(bool)
    rows=[]
    for i in positive:
        rc=np.unravel_index(mask[i].argmax(),mask[i].shape)
        rows.append((bool(gt[i][rc]),bool(score[i]>=threshold),float(np.sum(pred[i]&gt[i])/max(1,np.sum(pred[i]|gt[i])))))
    return dict(peak_in_mask=sum(p for p,_,_ in rows),accepted_peak_in_mask=sum(p and a for p,a,_ in rows),
                mean_iou=float(np.mean([iou for _,_,iou in rows])),missing=len(rows))

def arm(data,dev,aux,name):
    random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    net=Segment().cuda()
    net.center.copy_(data["x"].mean((0,2,3),keepdim=True));net.scale.copy_(data["x"].std((0,2,3),keepdim=True).clamp_min(.04))
    before={n:p.detach().cpu().clone() for n,p in net.named_parameters()}
    opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.004)
    pos,neg=[np.where(data["y"].cpu().numpy()==k)[0].tolist() for k in (1,0)]
    dy=dev["y"].cpu().numpy().astype(bool)
    gt=dev["m"].cpu().numpy()[:,0]
    history=[];best=None;grad=0.
    for epoch in range(30):
        net.train()
        for step in range(16):
            ids=random.choices(pos,k=8)+random.choices(neg,k=8)
            x,m,y=(data[k][ids] for k in ("x","m","y"))
            if aux:
                ids=random.sample(range(len(aux["y"])//2),4)
                ids=[j for i in ids for j in (2*i,2*i+1)]
                x,m,y=[torch.cat((v,aux[k][ids])) for k,v in zip(("x","m","y"),(x,m,y))]
            if random.random()<.5:
                x=x.flip([-1]);m=m.flip([-1])
            score,logit=net(x)
            spatial=F.binary_cross_entropy_with_logits(logit,m,reduction="none")
            region=(spatial*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1)
            background=(spatial*(1-m)).mean((1,2,3))
            hard=(logit*(1-m)-15*m).flatten(1).topk(32).values
            focus=F.softplus(hard).mean(1)
            loss=F.binary_cross_entropy_with_logits(score,y)+.6*(region+background+.25*focus).mean()
            opt.zero_grad();loss.backward()
            grad=max(grad,float(net.layers[0].weight.grad.abs().max()))
            torch.nn.utils.clip_grad_norm_(net.parameters(),4.);opt.step()
        s,mask=predict(net,dev["x"])
        candidates=[]
        for t in np.r_[np.unique(s),s.max()+1]:
            metric=metrics(dy,s,t)
            if metric["fpr"]>.20:
                continue
            key=(metric["f2"],metric["precision"],-metric["fpr"])
            candidates.append((key,float(t),metric))
        _,t,metric=max(candidates,key=lambda item:item[0])
        loc=locations(mask,gt,dy,s,t)
        key=(metric["f2"],loc["accepted_peak_in_mask"],metric["precision"],-metric["fpr"])
        history.append(dict(epoch=epoch+1,metric=metric,locations=loc,threshold=t))
        if best is None or key>best:
            best=key
            ck=dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},threshold=t,epoch=epoch+1,arm=name)
    torch.save(ck,HERE/(name+".pt"))
    changed=sum(not torch.equal(p,ck["state"][n]) for n,p in before.items())
    assert grad>0 and changed>0
    write(HERE/(name+"-training.json"),dict(history=history,device=torch.cuda.get_device_name(),steps=480,
          changed_parameter_tensors=changed,maximum_gradient=grad,trained_parameters=sum(p.numel() for p in net.parameters())))
    print(name,"dev",history[ck["epoch"]-1],flush=True)
    return best,ck

def train():
    if (HERE/"frozen.json").exists():
        raise FileExistsError("Frozen run exists")
    manifest()
    features=Features()
    data=dataset("train",features);dev=dataset("dev",features);aux=auxiliary(features)
    print("Prepared real train/development photographs",len(data["rows"]),len(dev["rows"]),len(aux["y"]),flush=True)
    variants=[arm(data,dev,None,"physical_assemblies"),arm(data,dev,aux,"also_slot_removal")]
    _,ck=max(variants,key=lambda pair:pair[0])
    torch.save(ck,HERE/"model.pt")
    write(HERE/"frozen.json",dict(selected=ck["arm"],epoch=ck["epoch"],threshold=ck["threshold"],
          files={p:sha(HERE/p) for p in ("model.py","train.py","manifest.json","protocol.json","external-plan.json","model.pt")},
          training=dict(Counter(r["category"] for r in data["rows"])),external_used_for_selection=False))

if __name__=="__main__":
    train()
