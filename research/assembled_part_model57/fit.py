"""Supervise known part identities in physical assemblies, with loose-part replay."""
import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from PIL import Image
from adapter import HERE,BASE,base,crop_box
from train import images as read_replay,augment,metrics as old_metrics,IDS
from acquire import R,read,write

SOURCE=R/"assembled_part_photos57"

def decode(source):
    data=read(source/"manifest.json")
    rows=[]
    for photo in data["photos"]:
        role=photo.get("role",photo.get("split"))
        if role not in ("train","dev","test"):
            raise ValueError("Source manifest needs an explicit train/dev/test role for each physical build")
        if role=="test":continue
        p=(source/photo["path"]).resolve()
        if not p.is_relative_to(source.resolve()):raise ValueError("Unexpected photo path")
        with Image.open(p) as im:
            rgb=im.convert("RGB")
            for box in photo["regions"]:
                design=str(box["design_id"])
                if design.lower() in ("","none","unknown","unverified"):continue
                crops=[base.prep(crop_box(rgb,box["bbox_xyxy"],m)) for m in ((0.,.06,.13) if role=="train" else (0.,))]
                rows.append(dict(role=role,part_id=design,group=photo["group"],path=photo["path"],
                                 instance=box.get("instance_id"),views=torch.stack(crops)))
    tr,dv=([r for r in rows if r["role"]==s] for s in ("train","dev"))
    if not tr or {r["group"] for r in tr}&{r["group"] for r in dv}:raise ValueError("No usable physical training or crossed sources")
    return tr,dv

def candidate_score(metrics):
    known=metrics["known"]
    return ((metrics["correct"]-metrics["wrong"])/max(1,known)-
            metrics["outside_accepted"]/max(1,metrics["outside"]))

def calibration(data):
    # With multiple domains, each dev domain contributes equal weight.
    best=None
    for prob in (.12,.20,.30,.45,.60,.75,.9):
        for margin in (.01,.05,.12,.22,.30):
            gate=dict(prob=prob,margin=margin)
            met=[old_metrics(rows,base.decide(logits,IDS,gate)) for rows,logits in data]
            valid=[m for m in met if m["known"]]
            cover=sum((m["correct"]+m["wrong"])/m["known"] for m in valid)/max(1,len(valid))
            score=sum(candidate_score(m) for m in met)/len(met)
            key=(cover>=.25,score,sum(m["correct"] for m in met),prob,margin)
            if best is None or key>best[0]:best=(key,gate,met)
    return best

@torch.inference_mode()
def predict_logits(net,x):
    net.eval()
    return torch.cat([base.multiview(net,block) for block in x.split(24)])

def run():
    if (HERE/"release.json").exists():raise FileExistsError("Frozen experiment already exists")
    torch.manual_seed(5717)
    torch.set_num_threads(2)
    assembled,assembled_dev=decode(SOURCE)
    xs=torch.stack([r["views"] for r in assembled]).cuda()
    ys=torch.tensor([IDS.index(r["part_id"]) if r["part_id"] in IDS else len(IDS) for r in assembled],device="cuda")
    sampling_id=lambda r:r["part_id"] if r["part_id"] in IDS else "other"
    per=Counter((r["group"],sampling_id(r)) for r in assembled)
    per_group=Counter(p for _,p in per)
    group_weights=torch.tensor([(.65 if sampling_id(r)=="other" else 1.)/
                (per[r["group"],sampling_id(r)]*per_group[sampling_id(r)]) for r in assembled],device="cuda")
    records=read(BASE/"manifest.json")
    replay=[r for r in records if r["role"] in ("train","cad")]
    neg_counts=Counter((r["part_id"] if r["part_id"] in IDS else "other",r["role"]) for r in replay)
    w=torch.tensor([1/(neg_counts[(r["part_id"] if r["part_id"] in IDS else "other",r["role"])]*
        sum(k[0]==(r["part_id"] if r["part_id"] in IDS else "other") for k in neg_counts)) for r in replay],device="cuda")
    xr=read_replay(replay)
    yr=torch.tensor([IDS.index(r["part_id"]) if r["part_id"] in IDS else len(IDS) for r in replay],device="cuda")
    loose_dev=[r for r in records if r["role"]=="dev"]
    dev=[(loose_dev,read_replay(loose_dev))]
    if assembled_dev:dev.append((assembled_dev,torch.stack([r["views"][0] for r in assembled_dev]).cuda()))
    initial=base.PartRecognizer()
    teacher=initial.net.eval().requires_grad_(False)
    ancestor=copy.deepcopy(teacher.state_dict())
    base_cal=calibration([(rows,predict_logits(teacher,test)) for rows,test in dev])
    selected=None;best=None;trace=[]
    assembled_samples=Counter()
    started=time.monotonic()
    for name,idx,rate in (("head",13,.0003),("head_last_two",11,.00018)):
        torch.manual_seed(5717)
        net=base.PartNet(len(IDS)+1).cuda()
        net.load_state_dict(ancestor)
        for block in net.features[:idx]:block.requires_grad_(False)
        optimizer=torch.optim.AdamW([{"params":net.head.parameters(),"lr":rate},{"params":net.features[idx:].parameters(),"lr":rate/3}],weight_decay=.015)
        for epoch in range(1,13):
            net.train()
            for block in net.features[:idx]:block.eval()
            loss_avg=0
            for _ in range(8):
                a=torch.multinomial(group_weights,12,replacement=True)
                assembled_samples.update(assembled[j]["part_id"] for j in a.tolist())
                v=torch.randint(3,(12,),device="cuda")
                ri=torch.multinomial(w,36,replacement=True)
                ar,rr=augment(xs[a,v]),augment(xr[ri])
                logits=net(torch.cat((ar,rr)))
                with torch.no_grad():reference=teacher(rr)
                # Keep real assembly supervision explicit. Replay anchors familiar designs and
                # distillation penalizes changes away from observed assembly evidence.
                loss=(.45*F.cross_entropy(logits[:12],ys[a],label_smoothing=.1)
                      +.23*F.cross_entropy(logits[12:],yr[ri],label_smoothing=.05)
                      +.32*4*F.kl_div((logits[12:]/2).log_softmax(-1),(reference/2).softmax(-1),reduction="batchmean"))
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();loss_avg+=float(loss.detach())
            if epoch not in (1,3,6,12):continue
            score,gate,met=calibration([(rows,predict_logits(net,test)) for rows,test in dev])
            stat=dict(candidate=name,epoch=epoch,loss=loss_avg/8,gate=gate,dev_by_domain=met,score=score[1],
                      trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad))
            trace.append(stat)
            if selected is None or score>selected:
                selected,winner=score,stat
                best=copy.deepcopy({k:v.detach().cpu() for k,v in net.state_dict().items()})
    torch.save(best,HERE/"model.pt")
    # Preserve individual observations and which actual assemblies contributed gradients.
    clean=lambda r:{k:v for k,v in r.items() if k!="views"}
    write(HERE/"used-regions.json",dict(training=[clean(r) for r in assembled],development=[clean(r) for r in assembled_dev]))
    write(HERE/"training.json",dict(assembly_training_regions=len(assembled),assembly_training_photos=len({r["path"] for r in assembled}),
        physical_training_groups=sorted({r["group"] for r in assembled}),train_designs=Counter(r["part_id"] for r in assembled),
        development_assemblies=sorted({r["group"] for r in assembled_dev}),development_domains=["loose"]+(["assembled"] if assembled_dev else []),
        reused_loose_train=sum(r["role"]=="train" for r in replay),reused_cad_train=sum(r["role"]=="cad" for r in replay),
        original_dev_policy=base_cal[1],original_dev_metrics=base_cal[2],history=trace,winner=winner,
        optimizer_steps_per_run=96,runs=2,actual_sampled_assembly_views=assembled_samples,
        local_gpu=torch.cuda.get_device_name(0),elapsed_seconds=time.monotonic()-started))
    write(HERE/"release.json",dict(catalog=IDS,candidate_gate=winner["gate"],baseline_candidate_gate=base_cal[1],
        strict_gate=initial.gate,model_sha256=hashlib.sha256((HERE/"model.pt").read_bytes()).hexdigest(),
        sources_sha256=hashlib.sha256((SOURCE/"manifest.json").read_bytes()).hexdigest(),
        files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ("adapter.py","fit.py","used-regions.json","training.json","protocol.json")},
        previous_or_new_external_evaluation_used_for_calibration=False))
    print("FINAL",winner,"training",Counter(r["part_id"] for r in assembled))

if __name__=="__main__":run()
