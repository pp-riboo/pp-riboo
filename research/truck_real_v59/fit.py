"""GPU training. Only training groups are decoded or used by the optimizer."""
from collections import defaultdict
import random
import time

import torch
from torch.nn import functional as F

from vision import ErrorExamples, HERE, PRIVATE, case, digest, features, inside, match_patch, read, write


def balanced_loss(scores,mask):
    if not mask.any() or mask.all():
        raise ValueError("Invalid region labels")
    return .5*(F.softplus(-scores[mask]).mean()+F.softplus(scores[~mask]).mean())


def fit():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    rng=random.Random(5941)
    torch.manual_seed(5941)
    torch.cuda.manual_seed_all(5941)
    start=time.perf_counter()
    rows=[r for r in read(PRIVATE/"manifest.json") if r["split"]=="train"]
    groups=defaultdict(list)
    for r in rows:
        groups[case(r)].append(r["id"])
    inputs={(r["id"],m):features(r,m) for r in rows for m in range(4)}
    rois=read(HERE/"regions.json")["cases"]
    annotated={}
    for g,ids in groups.items():
        if g in rois:
            annotated[g]=[(key,rois[g]["views"][key.split("-v")[-1]]) for key in ids if key.split("-v")[-1] in rois[g]["views"]]
    assert len(annotated)==3 and all(len(v)==2 for v in annotated.values())
    model=ErrorExamples().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.02)
    logs=[]
    for update in range(90):
        support,query=[],[]
        for ids in groups.values():
            a,b=rng.sample(ids,2)
            support.append(inputs[a,rng.randrange(4)]["global_feat"])
            query.append(inputs[b,rng.randrange(4)]["global_feat"])
        support=model.image_code(torch.stack(support))
        query=model.image_code(torch.stack(query))
        labels=torch.arange(len(support),device="cuda")
        sims=(query@support.T)/.065
        retrieval=.5*(F.cross_entropy(sims,labels)+F.cross_entropy(sims.T,labels))
        local=[]
        for examples in annotated.values():
            (a,abox),(b,bbox)=rng.sample(examples,2)
            ref,q=inputs[a,rng.randrange(4)],inputs[b,rng.randrange(4)]
            positives=inside(q["xy"],bbox)
            scores=match_patch(ref,abox,q,model)
            # Pairwise comparisons learn which reference patches transfer to the same site.
            background=scores[~positives].topk(min(20,int((~positives).sum()))).values
            pair=F.softplus((background[:,None]-scores[positives][None,:]+.04)*12).mean()
            generic=balanced_loss(10*model.region(model.patch_code(q["patch"])).flatten(),positives)
            local.append(pair+generic)
        localization=torch.stack(local).mean()
        optimizer.zero_grad()
        (retrieval+.6*localization).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        optimizer.step()
        if update in (0,29,59,89):
            logs.append(dict(update=update+1,retrieval=float(retrieval.detach()),localization=float(localization.detach())))
    torch.save(model.state_dict(),PRIVATE/"model.pt")
    lock=dict(gpu=torch.cuda.get_device_name(),weights=digest(PRIVATE/"model.pt"),
              code={p:digest(HERE/p) for p in ("vision.py","fit.py","intake.py","protocol.json","regions.json")},
              inputs=digest(PRIVATE/"manifest.json"),training_photos=len(rows),training_cases=len(groups),
              supervised_locations=sum(map(len,annotated.values())),optimizer_updates=90,
              trainable_parameters=sum(p.numel() for p in model.parameters()),loss=logs,
              optimizer_seconds=round(time.perf_counter()-start,2),
              checkpoint_selection="fixed update 90; no evaluation input used")
    write(PRIVATE/"freeze.json",lock)
    print({k:lock[k] for k in ("gpu","training_photos","training_cases","optimizer_updates","loss","weights")})


if __name__=="__main__":
    fit()
