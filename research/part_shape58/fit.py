"""Supervise physical assembly crops and a height-family task. No held-out test input."""
import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import time

from PIL import Image
import torch
from torch.nn import functional as F
from recognizer import HERE, RESEARCH, IDS, ShapeHead, decisions, digest, evidence, family, foundation, image_views, prefix, read

SOURCE = RESEARCH/"assembled_photos58"
REPLAY = RESEARCH/"parts_real_v57/manifest.json"
PREVIOUS = RESEARCH/"assembled_part_photos57/manifest.json"
SEED = 5824

def write(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

def load_image(base, row):
    p = (base/row["path"]).resolve()
    if not p.is_relative_to(base.resolve()):
        raise ValueError("Image outside source folder")
    if row.get("sha256") and row["sha256"]!=digest(p):
        raise ValueError("Physical source changed")
    with Image.open(p) as img:
        return img.convert("RGB")

def replay():
    result=[]
    for r in read(REPLAY):
        if r["role"] not in ("train","cad","dev"):
            continue
        meta=dict(split="dev" if r["role"]=="dev" else "train",source=r["role"],group=r["source_group"],
                  design=r["part_id"],path=r["root"]+"/"+r["path"])
        result.append((meta,load_image(RESEARCH/r["root"],r)))
    return result

def assembly(manifest, source_name):
    result=[]
    for photo in read(manifest)["photos"]:
        split=photo.get("split",photo.get("role"))
        if split not in ("train","dev"):
            raise ValueError("Training loader accepts only separate training and development manifests")
        img=load_image(manifest.parent,photo)
        for region in photo["regions"]:
            coords=region.get("bbox_xyxy_norm",region.get("bbox_xyxy"))
            if not(coords and 0<=coords[0]<coords[2]<=1 and 0<=coords[1]<coords[3]<=1):
                raise ValueError("Invalid normalized part annotation")
            w,h=img.size
            xy=(int(coords[0]*w),int(coords[1]*h),min(w,int(coords[2]*w+.999)),min(h,int(coords[3]*h+.999)))
            part=region["design_id"]
            if str(part).lower() in ("unknown","none",""):
                raise ValueError("Each region needs a verified design ID")
            meta=dict(split=split,source=source_name,group=photo["group"],design=str(part),path=photo["path"],bbox=coords)
            result.append((meta,img.crop(xy)))
    return result

@torch.no_grad()
def encode(backbone, examples):
    tokens=[]; ratios=[]; meta=[]
    for i in range(0,len(examples),12):
        batch=examples[i:i+12]
        views,r=zip(*(image_views(img) for _,img in batch))
        encoded=prefix(backbone,torch.stack(views).flatten(0,1).cuda())
        tokens.append(encoded.reshape(len(batch),2,*encoded.shape[1:]).half().cpu())
        ratios.extend(r);meta.extend(m for m,_ in batch)
    return dict(meta=meta,tokens=torch.cat(tokens),ratio=torch.tensor(ratios))

def build_cache():
    cache=HERE/"cache"
    cache.mkdir(exist_ok=True)
    features=encode(foundation("cuda"),replay())
    features["checksums"]=[digest(REPLAY),digest(HERE/"recognizer.py")]
    torch.save(features,cache/"replay.pt")
    print("Cached split-labelled training/development features",len(features["meta"]),flush=True)

def counts(rows, pred):
    m=Counter()
    for r,p in zip(rows,pred):
        k=r["design"]; top=p["top_design"];obs=p["observed_design"]
        if k in IDS:
            m["known"]+=1
            m["top1"]+=top==k
            m["correct"]+=obs==k
            m["wrong"]+=obs not in (None,k)
        else:
            m["outside"]+=1
            m["outside_accepted"]+=obs is not None
    return {s:m[s] for s in ("known","correct","top1","wrong","outside","outside_accepted")}

def utility(m):
    terms=[]
    if m["known"]:
        terms.append((m["correct"]-m["wrong"])/m["known"])
    if m["outside"]:
        terms.append(-m["outside_accepted"]/m["outside"])
    return sum(terms)/len(terms)

def calibrate(domains):
    protocol=read(HERE/"protocol.json")
    winner=None
    for p in protocol["gates"]["prob"]:
        for mar in protocol["gates"]["margin"]:
            gate=dict(prob=p,margin=mar)
            scores={g:counts(meta,decisions(logits,gate)) for g,(meta,logits) in domains.items()}
            assembled=[utility(m) for g,m in scores.items() if g!="loose"]
            score=utility(scores["loose"])
            if assembled:
                score=.30*score+.70*sum(assembled)/len(assembled)
            key=(score,sum(m["correct"] for m in scores.values()),
                 -sum(m["wrong"]+m["outside_accepted"] for m in scores.values()),p,mar)
            if winner is None or key>winner[0]:
                winner=key,gate,scores
    return winner

def sample_weights(meta, indexes, physical):
    group=lambda r:(r["source"], r["group"]) if physical else r["source"]
    label=lambda r:r["design"] if r["design"] in IDS else "_other"
    count=Counter((label(meta[i]),group(meta[i])) for i in indexes)
    groups=Counter(k for k,g in count)
    values=[]
    for j in indexes:
        k,g=label(meta[j]),group(meta[j])
        priority=1.55 if k in {"3001","3020","3031","3003"} else 1.
        values.append(priority/count[k,g]/groups[k])
    return torch.tensor(values,device="cuda"),torch.tensor(indexes,device="cuda")

def draw(distribution,n):
    weight,ids=distribution
    return ids[torch.multinomial(weight,n,replacement=True)]

@torch.inference_mode()
def val_logits(net,tx,r,ix):
    net.eval()
    vals=[]
    for j in ix.split(16):
        features=tx[j]
        p,s=net(features.flatten(0,1),r[j].repeat_interleave(2))
        vals.append(evidence(p,s).reshape(len(j),2,-1).mean(1).cpu())
    return torch.cat(vals)

def fit():
    if (HERE/"release.json").exists():
        raise FileExistsError("Experiment frozen")
    source=SOURCE/"train-dev.json"
    started=time.monotonic()
    seed=SEED
    backbone=foundation("cuda")
    cache=HERE/"cache/replay.pt"
    replay_features=torch.load(cache,weights_only=True,map_location="cpu")
    if replay_features["checksums"]!=[digest(REPLAY),digest(HERE/"recognizer.py")]:
        raise ValueError("Rebuild replay feature cache")
    old=assembly(PREVIOUS,"previous-assembly")
    new=assembly(source,"new-assembly")
    if not any(r["split"]=="train" for r,_ in new):
        raise ValueError("Requires new verified physical assembly training")
    asm=encode(backbone,old+new)
    meta=replay_features["meta"]+asm["meta"]
    split_groups={s:{r["group"] for r in meta if r["split"]==s} for s in ("train","dev")}
    if split_groups["train"]&split_groups["dev"]:
        raise ValueError("A physical group occurs in training and development")
    tx=torch.cat((replay_features["tokens"],asm["tokens"])).cuda()
    ratios=torch.cat((replay_features["ratio"],asm["ratio"])).cuda()
    del replay_features,asm
    y=torch.tensor([IDS.index(r["design"]) if r["design"] in IDS else len(IDS) for r in meta],device="cuda")
    families=torch.tensor([family(r["design"]) for r in meta],device="cuda")
    is_assembly=lambda r:r["source"].endswith("-assembly")
    train=[i for i,r in enumerate(meta) if r["split"]=="train"]
    adist=sample_weights(meta,[i for i in train if is_assembly(meta[i])],True)
    rdist=sample_weights(meta,[i for i in train if not is_assembly(meta[i])],False)
    domains=defaultdict(list)
    for i,r in enumerate(meta):
        if r["split"]=="dev":
            domains[r["group"] if is_assembly(r) else "loose"].append(i)
    winner=None; history=[]; seen=Counter()
    for tune in (False,True):
        torch.manual_seed(seed)
        net=ShapeHead(backbone,tune).cuda()
        params=[p for p in net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=.0007,weight_decay=.025)
        for step in range(1,121):
            net.train()
            idx=torch.cat((draw(adist,14),draw(rdist,26)))
            seen.update(meta[i]["source"] for i in idx.tolist())
            views=torch.randint(2,(len(idx),),device="cuda")
            p,s=net(tx[idx,views],ratios[idx])
            loss=F.cross_entropy(p,y[idx],label_smoothing=.06)+.55*F.cross_entropy(s,families[idx],label_smoothing=.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,2.)
            opt.step()
            if step not in (36,72,120):continue
            raw={g:([meta[i] for i in ix],val_logits(net,tx,ratios,torch.tensor(ix,device="cuda"))) for g,ix in domains.items()}
            score,gate,dev=calibrate(raw)
            rec=dict(tune=tune,step=step,gate=gate,dev=dev,score=score[0],final_batch_loss=float(loss.detach()),
                     trainable=sum(p.numel() for p in params))
            history.append(rec)
            if winner is None or score>winner[0]:
                best=copy.deepcopy({k:v.cpu() for k,v in net.state_dict().items()})
                winner=(score,rec)
            print("development",tune,step,round(score[0],3),gate,flush=True)
    torch.save(best,HERE/"model.pt")
    chosen=winner[1]
    write(HERE/"used-regions.json",[r for r in meta if is_assembly(r)])
    write(HERE/"training.json", dict(gpu=torch.cuda.get_device_name(),seed=seed,elapsed_s=time.monotonic()-started,
        history=history,selected=chosen,optimizer_steps_per_condition=120,conditions=2,sampled_by_domain=seen,
        counts=Counter(r["source"]+"_"+r["split"] for r in meta),
        new_train=Counter(r["design"] for r in meta if r["source"]=="new-assembly" and r["split"]=="train"),
        new_dev=Counter(r["design"] for r in meta if r["source"]=="new-assembly" and r["split"]=="dev")))
    write(HERE/"release.json",dict(tune=chosen["tune"],gate=chosen["gate"],strict_gate={"prob":.90,"margin":.30},model_sha256=digest(HERE/"model.pt"),
        new_train_dev_sha256=digest(source),v57_train_sha256=digest(PREVIOUS),replay_sha256=digest(REPLAY),
        code={n:digest(HERE/n) for n in ("protocol.json","recognizer.py","fit.py","training.json","used-regions.json")},
        seed=seed,held_out_test_used_for_training_or_selection=False))
    print("frozen",chosen,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache-replay",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires working CUDA")
    if args.cache_replay:build_cache()
    else:fit()
