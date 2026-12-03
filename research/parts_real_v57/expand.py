"""Compare a broad real-brick negative curriculum using only development photographs."""
from collections import Counter,defaultdict
import copy
import hashlib
import math
import time
import torch
from torch.nn import functional as F
from acquire import HERE,R,read,write
from train import IDS,images,calibrate,augment,SEED,gated_score
from infer import PartNet,multiview

def additional(rows):
    forbidden={r["source_group"] for r in rows if r["role"] not in ("train","cad")}
    held_ids={r["part_id"] for r in rows if r["role"] in ("test","additional","dev","old45") and r["part_id"] not in IDS}
    existing={r["source_member"] for r in rows}
    latest=read(R/"parts_v47/manifest.json")
    held_hashes={r["sha256"] for r in rows if r["role"] not in ("train","cad")}
    bins=defaultdict(list)
    for r in latest:
        if (r["split"]!="train" or r["domain"]!="photo" or r["part_id"] in set(IDS)|held_ids
                or r["source_group"] in forbidden or r["source_member"] in existing or r["sha256"] in held_hashes):
            continue
        bins[r["part_id"]].append(dict(r,root="parts_v47",role="train",session=r["source_group"]))
    # Per-design cap, balancing the diversity of shapes. No held-out image score is used.
    return [r for p in sorted(bins) for r in sorted(bins[p],key=lambda r:r["source_member"])[:5]]

def main():
    if (HERE/"release.json").exists():raise FileExistsError("Final model already selected")
    lock=read(HERE/"frozen.json")
    model=HERE/"model.pt"
    assert hashlib.sha256(model.read_bytes()).hexdigest()==lock["model_sha256"]
    state=torch.load(model,map_location="cpu",weights_only=True)
    rows=read(HERE/"manifest.json")
    add=additional(rows)
    write(HERE/"additional-train.json",add)
    tr=[r for r in rows if r["role"] in ("train","cad")]+add
    dv=[r for r in rows if r["role"]=="dev"]
    unknown=sorted({r["part_id"] for r in tr if r["part_id"] not in IDS})
    labels=IDS+unknown
    x,xd=images(tr),images(dv)
    target=torch.tensor([labels.index(r["part_id"]) for r in tr],device="cuda")
    count=Counter((r["part_id"],r["role"]) for r in tr)
    weights=[]
    for r in tr:
        p=r["part_id"]
        mass=1 if p in IDS else len(IDS)*.65/len(unknown)
        roles=sum(1 for k in count if k[0]==p)
        weights.append(mass/roles/count[p,r["role"]])
    weights=torch.tensor(weights,device="cuda")
    base=read(HERE/"training.json")["winner"]
    best_key=(gated_score(base["dev"]),base["dev"]["correct"],base["dev"]["top1_correct"],-base["dev"]["outside_accepted"])
    winner=dict(base,weights="model.pt",outputs=len(IDS)+1)
    best_state=None
    history=[]
    start=time.monotonic()
    torch.manual_seed(SEED+19)
    net=PartNet(len(labels)).cuda()
    # Warm-start all convolutional weights and known design classifiers. Decompose the
    # prior unknown score into per-design negative logits, conserving its initial mass.
    state["head.5.weight"]=torch.cat((state["head.5.weight"][:-1],state["head.5.weight"][-1:].repeat(len(unknown),1)))
    state["head.5.bias"]=torch.cat((state["head.5.bias"][:-1],state["head.5.bias"][-1:].repeat(len(unknown))-math.log(len(unknown))))
    net.load_state_dict(state)
    for block in net.features[:9]:block.requires_grad_(False)
    opt=torch.optim.AdamW([{"params":net.head.parameters(),"lr":.0009},{"params":net.features[9:].parameters(),"lr":.00022}],weight_decay=.008)
    iterations=18
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=16*iterations,eta_min=.00003)
    for epoch in range(1,17):
        net.train()
        for block in net.features[:9]:block.eval()
        total=0
        for _ in range(iterations):
            i=torch.multinomial(weights,56,replacement=True)
            z=net(augment(x[i]))
            collapsed=torch.cat((z[:,:len(IDS)],z[:,len(IDS):].logsumexp(-1,keepdim=True)),1)
            loss=.55*F.cross_entropy(z,target[i],label_smoothing=.035)+.45*F.cross_entropy(collapsed,target[i].clamp(max=len(IDS)),label_smoothing=.035)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
            total+=float(loss.detach())
        if epoch not in (2,4,8,12,16):continue
        net.eval()
        with torch.inference_mode():logits=torch.cat([multiview(net,t) for t in xd.split(24)])
        score,gate,metric=calibrate(logits,dv)
        key=(score[0],metric["correct"],metric["top1_correct"],-metric["outside_accepted"])
        info=dict(run="broad_negative_ids",epoch=epoch,training_loss=total/iterations,dev=metric,gate=gate,utility=score[0],
                  outputs=len(labels),weights="model-broad.pt")
        print(epoch,metric,gate,flush=True)
        history.append(info)
        if key>best_key:
            best_key,winner=key,info
            best_state=copy.deepcopy({k:v.detach().cpu() for k,v in net.state_dict().items()})
    if best_state is None:
        # Still retain the trained alternative for audit even when development rejects it.
        torch.save(net.cpu().state_dict(),HERE/"model-broad.pt")
    else:torch.save(best_state,HERE/"model-broad.pt")
    write(HERE/"broad-training.json",dict(history=history,selected=winner,added_real_count=len(add),added_designs=len({r["part_id"] for r in add}),
        train_photos=sum(r["role"]=="train" for r in tr),optimizer_steps=iterations*16,elapsed_seconds=time.monotonic()-start,
        trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),classes=labels,physical_negative_designs=len(unknown)))
    files=["infer.py","expand.py","train.py","evaluate.py","training.json","manifest.json","broad-training.json","additional-train.json"]
    write(HERE/"release.json",dict(catalog=IDS,gate=winner["gate"],weights=winner["weights"],outputs=winner["outputs"],
        model_sha256=hashlib.sha256((HERE/winner["weights"]).read_bytes()).hexdigest(),test_answers_used=False,
        files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in files}))

if __name__=="__main__":main()
