"""Fit a spatial, foreground-crop residual on visible errors in rendered origami.

For scoring one photograph, only the photograph and supplied guide stage are
used. Paired normal renders only determine which generated errors are visible
in the evaluation/training annotations, matching the published v40 protocol.
"""
import argparse
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
AREA=HERE.parent/"guide_v40"
OLD=HERE.parent/"guide_v39"
sys.path.insert(0,str(AREA))
from model import Net, LABELS

PAPER=[LABELS.index(name) for name in ("normal","underfold","wrong_crease","wrong_direction")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parents():
    models=[]
    for folder in (OLD,AREA):
        lock=read(folder/"results/frozen.json")
        assert digest(folder/"results/model.pt")==lock["model_sha256"]
        assert digest(folder/"results/normal-bank.pt")==lock["bank_sha256"]
        ck=torch.load(folder/"results/model.pt",weights_only=True,map_location="cpu")
        m=Net(len(ck["keys"])).cuda().eval()
        m.load_state_dict(ck["state"])
        bank=torch.load(folder/"results/normal-bank.pt",weights_only=True,map_location="cpu")
        models.append((m,ck["keys"],{k:v["features"].cuda() for k,v in bank.items()},lock))
    return models


def normalize(x):
    t=x.cuda().permute(0,3,1,2).float()/255.
    return (t-t.new_tensor([.485,.456,.406])[None,:,None,None])/t.new_tensor([.229,.224,.225])[None,:,None,None]


def foreground(rgb):
    # Guide renders have a plain background. Real-background behaviour is
    # untested. If the support touches all edges, retain the original frame.
    border=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
    contrast=np.abs(rgb.astype(np.int16)-np.median(border,axis=0)).max(2)
    yy,xx=np.nonzero(contrast>27)
    if len(yy)<25:
        return rgb
    pad=max(3,round(.08*max(xx.max()-xx.min(),yy.max()-yy.min())))
    box=(max(0,xx.min()-pad),max(0,yy.min()-pad),
         min(rgb.shape[1],xx.max()+pad+1),min(rgb.shape[0],yy.max()+pad+1))
    return np.array(ImageOps.pad(Image.fromarray(rgb).crop(box),(224,224),
                                color=tuple(np.median(border,axis=0).astype(int)),method=Image.Resampling.BILINEAR))


@torch.inference_mode()
def extract(images,keys,models):
    whole=normalize(torch.from_numpy(np.stack(images)))
    crop=normalize(torch.from_numpy(np.stack([foreground(a) for a in images])))
    m,stage_keys,bank,_=models[1]
    context=torch.tensor([stage_keys.index(k) for k in keys],device="cuda")
    base,_,global_feature=m(whole,context)
    features=F.adaptive_avg_pool2d(m.features(crop),(2,2)).flatten(2).transpose(1,2)
    similarity=torch.stack([(F.normalize(f,dim=0) @ bank[k].T).max() for f,k in zip(global_feature,keys)])
    app=base.clone(); app_sim=similarity.clone()
    old,old_keys,old_bank,_=models[0]
    indices=[i for i,k in enumerate(keys) if k in old_keys]
    if indices:
        context_old=torch.tensor([old_keys.index(keys[i]) for i in indices],device="cuda")
        old_logits,_,pooled=old(whole[indices],context_old)
        app[indices]=old_logits
        app_sim[indices]=torch.stack([(F.normalize(f,dim=0)@old_bank[keys[i]].T).max() for i,f in zip(indices,pooled)])
    return tuple(t.cpu() for t in (features, m.context(context), base, similarity, app, app_sim))


def load_split(rows,role,models):
    batch=[];batch_keys=[];items=[];target=[];ids=[];hidden=0
    for r in rows:
        if r["split"]!=role:continue
        with Image.open(AREA/r["image"]) as im:
            rgb=np.array(im.convert("RGB"))
        if r["kind"]!="normal":
            with Image.open(AREA/r["normal"]) as im:
                normal=np.array(im.convert("RGB"),dtype=np.int16)
            if (np.abs(rgb.astype(np.int16)-normal).max(2)>15).mean()<.001:
                hidden+=1;continue
        batch.append(rgb);batch_keys.append(r["model_key"]);ids.append(r["guide_id"])
        target.append(LABELS.index(r["kind"]))
        if len(batch)==40:
            items.append(extract(batch,batch_keys,models));batch=[];batch_keys=[]
    if batch:
        items.append(extract(batch,batch_keys,models))
    # A fresh concatenation outside inference_mode yields tensors usable for gradients.
    values=[torch.cat(group).cuda() for group in zip(*items)]
    return (*values,torch.tensor(target,device="cuda"),ids,hidden)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(576,24),nn.LayerNorm(24),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(96+32,40),nn.SiLU(),nn.Dropout(.1),nn.Linear(40,len(LABELS)))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,spatial,stage,base):
        change=self.head(torch.cat((self.local(spatial).flatten(1),stage),dim=1))
        return base+5*torch.tanh(change/5)


def measure(probs,ys,sim,conf_gate,sim_gate):
    score,p=probs.softmax(1).max(1)
    valid=(score>=conf_gate)&(sim>=sim_gate)&torch.isin(p,p.new_tensor(PAPER))
    wrong=ys!=0; predicted_wrong=torch.isin(p,p.new_tensor(PAPER[1:]))
    return dict(images=len(p),correct=int((p==ys).sum()),normal_images=int((~wrong).sum()),
                normal_false_alerts=int((~wrong & predicted_wrong).sum()),error_images=int(wrong.sum()),
                error_as_normal=int((wrong & (p==0)).sum()),accepted_correct=int(((p==ys)&valid).sum()),
                held=int((~valid).sum()),accepted_false_alerts=int((~wrong&valid&predicted_wrong).sum()),
                accepted_errors_as_normal=int((wrong&valid&(p==0)).sum()),
                by_label={LABELS[i]:[int(((ys==i)&(p==i)).sum()),int((ys==i).sum())] for i in PAPER})


def metrics(data,head,models):
    x,c,base,sim,app,app_sim,y,ids,hidden=data
    old,new=models
    cg=lambda lock: float(lock["confidence_min"])
    sg=lambda lock: float(lock["similarity_min"])
    # v39/v40 presently use the same floors; assert instead of assuming if the
    # project changes. Router ownership is computed separately per full stage key.
    assert cg(old[3])==cg(new[3]) and sg(old[3])==sg(new[3])
    with torch.no_grad(): adjusted=head(x,c,base)
    result={}
    for name,logits,s in (("deployed_hint_v39_v40",app,app_sim),("v40",base,sim),("v54",adjusted,sim)):
        result[name]=measure(logits,y,s,cg(new[3]),sg(new[3]))
        result[name]["by_guide"]={}
        for design in sorted(set(ids)):
            subset=torch.tensor([name==design for name in ids],device="cuda")
            r=measure(logits[subset],y[subset],s[subset],cg(new[3]),sg(new[3]))
            result[name]["by_guide"][design]={k:r[k] for k in ("images","correct","normal_false_alerts","error_as_normal")}
    return dict(hidden_excluded=hidden,methods=result)


def train():
    if any((HERE/n).exists() for n in ("fold-model.pt","fold-frozen.json","fold-evaluation.json")):
        raise FileExistsError("Preserve completed run")
    torch.manual_seed(5414);torch.set_num_threads(2)
    models=parents()
    rows=[r for r in read(AREA/"records.json")["records"] if r["model_key"].startswith("paper-")]
    # Ensure per-camera normal image and all its error counterparts retain their split.
    owner={}
    for r in rows:
        assert owner.setdefault(r["normal"],r["split"])==r["split"]
    train=load_split(rows,"train",models);dev=load_split(rows,"dev",models)
    x,c,base,_,_,_,y,_,_=train
    head=Correction().cuda();init=[p.detach().cpu().clone() for p in head.parameters()]
    optim=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.008)
    counts=torch.bincount(y,minlength=len(LABELS)).float()
    weights=(counts.max()/counts.clamp_min(1)).sqrt().clamp_max(4)
    best=None;steps=0
    for ep in range(1,17):
        head.train()
        for ix in torch.randperm(len(y),device="cuda").split(64):
            logits=head(x[ix],c[ix],base[ix])
            loss=F.cross_entropy(logits,y[ix],weight=weights)
            optim.zero_grad(set_to_none=True);loss.backward();optim.step();steps+=1
        head.eval()
        dv=dev[6]
        with torch.no_grad(): pred=head(*dev[:3]).argmax(1)
        # Correct labels first, penalize actual errors assigned "normal".
        obj=(int((pred==dv).sum())-int(((dv!=0)&(pred==0)).sum()),int((pred==dv).sum()))
        if best is None or obj>best:
            best=obj;epoch=ep;state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(state);head.eval()
    changed=sum(not torch.equal(a,b.detach().cpu()) for a,b in zip(init,head.parameters()))
    assert changed
    torch.save(state,HERE/"fold-model.pt")
    save(HERE/"fold-frozen.json",dict(task="visible synthetic errors at the supplied stage",epochs=16,
        seed=5414,gpu_updates=steps,trainable_parameters=sum(p.numel() for p in head.parameters()),
        changed_tensors=changed,selected_epoch=epoch,train_visible=len(y),train_hidden_excluded=train[-1],
        training_mode="frozen guide-v40 CNN + trained foreground spatial/context residual",
        code_sha256=digest(Path(__file__)),model_sha256=digest(HERE/"fold-model.pt"),
        parent_sha256=[m[3]["model_sha256"] for m in models],split_sha256=digest(AREA/"records.json"),
        development=metrics(dev,head,models),test_accessed=False,app_applied=False))
    print("Frozen synthetic residual",len(y),steps,epoch,flush=True)


def loaded():
    lock=read(HERE/"fold-frozen.json")
    assert digest(HERE/"fold-model.pt")==lock["model_sha256"] and digest(Path(__file__))==lock["code_sha256"]
    assert digest(AREA/"records.json")==lock["split_sha256"]
    head=Correction().cuda().eval()
    head.load_state_dict(torch.load(HERE/"fold-model.pt",map_location="cpu",weights_only=True))
    return head


def evaluate():
    if (HERE/"fold-evaluation.json").exists():
        raise FileExistsError("Held-out evaluation already saved")
    torch.set_num_threads(2);head=loaded();models=parents()
    rows=[r for r in read(AREA/"records.json")["records"] if r["model_key"].startswith("paper-")]
    data=load_split(rows,"test",models)
    result=metrics(data,head,models)
    save(HERE/"fold-evaluation.json",dict(scope="historical held-out synthetic camera views of the same four authored designs",
        real_error_photos=0,app_applied=False,model_sha256=digest(HERE/"fold-model.pt"),**result))
    print({k:{x:r[x] for x in ("images","correct","normal_false_alerts","error_as_normal","held")} for k,r in result["methods"].items()})


def predict(image,key):
    head=loaded();models=parents()
    if not key.startswith("paper-") or key not in models[1][1]:
        raise ValueError("A known authored paper stage is required")
    with Image.open(image) as im:
        rgb=np.array(ImageOps.exif_transpose(im).convert("RGB").resize((224,224),Image.Resampling.BILINEAR))
    x,c,base,sim,_,_=extract([rgb],[key],models)
    with torch.no_grad(): score,idx=head(x.cuda(),c.cuda(),base.cuda()).softmax(1).max(1)
    lock=models[1][3]
    chosen=LABELS[int(idx)] if int(idx) in PAPER and float(score)>=lock["confidence_min"] and float(sim)>=lock["similarity_min"] else "uncertain"
    return dict(stage=key,hint=chosen,training_domain="synthetic",real_photo_validated=False,can_advance=False)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("command",choices=["train","evaluate","predict"])
    p.add_argument("--image",type=Path);p.add_argument("--key");args=p.parse_args()
    if args.command=="train":train()
    elif args.command=="evaluate":evaluate()
    elif args.image and args.key:print(predict(args.image,args.key))
    else:p.error("predict needs --key and --image")
