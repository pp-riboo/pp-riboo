"""Fit an open-vocabulary part-to-CAD metric from identity-labelled real crops."""
from runtime import *


def indices(rows):
    parts=sorted({r["canonical_family"] for r in rows})
    groups={domain:[[i for i,r in enumerate(rows) if r["canonical_family"]==p and r["domain"]==domain]
                    for p in parts] for domain in ("photo","render")}
    assert all(len(v)>=2 for vals in groups.values() for v in vals)
    return parts,groups


@torch.no_grad()
def assess(metric, records, x):
    parts,groups=indices(records)
    qidx=[i for cls in groups["photo"] for i in cls]
    truth=torch.tensor([parts.index(records[i]["canonical_family"]) for i in qidx],device=x.device)
    s=lookup(metric,x[qidx],[x[idx] for idx in groups["render"]])
    return s,truth


def calibration(scores,truth):
    other=scores.clone()
    other.scatter_(1,truth[:,None],-3)
    best=()
    for floor in [-1.,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9]:
        for margin in [0.,.005,.01,.02,.03,.04,.06,.08,.10,.12,.15,.20,.25,.30,.45,.7,2.01]:
            gate=dict(score=floor,margin=margin)
            pred,accept=policy(scores,gate)
            _,null_accept=policy(other,gate)
            false=int(null_accept.sum())
            correct=int(((pred==truth)&accept).sum())
            wrong=int(((pred!=truth)&accept).sum())
            if false<=int(.1*len(truth)) and (correct,-wrong,-false,-floor,-margin)>best:
                best=(correct,-wrong,-false,-floor,-margin)
                winner=dict(gate=gate,closed_correct=correct,closed_wrong=wrong,missing_id_false_accept=false)
    assert best
    return winner


def main():
    assert not (ROOT/"frozen.json").exists()
    parent.setup(5207)
    train=catalog("train")
    dev=catalog("dev")
    reserved=["3022","3031","41682","99206"]
    assert not {r["part_id"] for r in train} & set(reserved)
    dev_ids=sorted({r["canonical_family"] for r in dev},key=lambda p:hashlib.sha256(("v52part-dev/"+p).encode()).hexdigest())
    choose=set(dev_ids[::2])
    select=[r for r in dev if r["canonical_family"] in choose]
    cal=[r for r in dev if r["canonical_family"] not in choose]
    groups=[train,select,cal]
    plan=dict(seed=5207,epochs=32,steps_per_epoch=12,train_families=sorted({r["canonical_family"] for r in train}),
              selection_families=sorted(choose),calibration_families=sorted(set(dev_ids)-choose),
              excluded_existing_probe_families=reserved,source_counts=[{d:sum(r["domain"]==d for r in g) for d in ("photo","render")} for g in groups],
              source_manifests={k:digest(p) for k,p in [("v47",CORPUS/"manifest.json"),("extra_train",ROOT/"additional-train.json"),("extra_dev",ROOT/"additional-dev.json")] if p.exists()},
              parent_checkpoint=digest(PARENT/"model.pt"),selection="top1 then mean reciprocal rank on disjoint selection families",
              gate="Maximize correct accepted IDs subject to <=10% false acceptance on calibration images when actual ID is removed from gallery",
              scores="Grayscale native-aspect crop with shared layer3/4 descriptors, 4 right-angle orientations, identity-specific multi-view CAD bank",
              evaluation="Prior test families, additional preselected test photos, and v51 whole-image four-catalog-ID probe. Threshold and model locked before scoring.",
              external_probe="Use same crops for each catalog ID: select the fixed previous region proposal with largest IoU to a background-contrast estimate, then compare the single selected box against each CAD. Clinical/assembly damage labels unavailable.")
    write(ROOT/"plan.json",plan)
    extractor=Extractor()
    batches=[features_for(g,extractor).cuda() for g in groups]
    del extractor
    torch.cuda.empty_cache()
    x,xs,xc=batches
    ids,by=indices(train)
    model=IdentityMetric(x.shape[-1]).cuda()
    initial={k:t.detach().clone() for k,t in model.named_parameters()}
    opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.015)
    rng=np.random.default_rng(5207)
    best=(-1,-1.)
    hist=[]
    for epoch in range(1,33):
        losses=[]
        model.train()
        for _ in range(12):
            classes=rng.choice(len(ids),min(36,len(ids)),replace=False)
            grouped=rng.permutation(len(classes))[:24]
            q_ids=[rng.choice(by["photo"][classes[k]],2,replace=False).tolist() for k in grouped]
            qidx=torch.tensor(np.array(q_ids).flatten(),device="cuda")
            cidx=torch.tensor([rng.choice(by["render"][c],3,replace=False).tolist() for c in classes],device="cuda")
            targets=torch.as_tensor(np.repeat(grouped,2),device="cuda")
            q=model.encode(x[qidx],"photo")
            gallery=model.encode(x[cidx],"render").flatten(1,2)
            s=torch.einsum("qrd,kvd->qrkv",q,gallery).amax(-1).mean(1)
            loss=F.cross_entropy(s/.065,targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(loss.item())
        model.eval()
        scores,truth=assess(model,select,xs)
        rank=(scores>scores.gather(1,truth[:,None])).sum(1)+1
        metric=(int((scores.argmax(1)==truth).sum()),float((1/rank.float()).mean()))
        if metric>best:
            best=metric
            torch.save(dict(state={n:p.detach().cpu().clone() for n,p in model.state_dict().items()},
                            dimension=int(x.shape[-1]),epoch=epoch),ROOT/"model.pt")
        hist.append(dict(epoch=epoch,loss=float(np.mean(losses)),select_correct=metric[0],select_mrr=metric[1]))
        if epoch%8==0: print("trained",epoch,"selection",metric,flush=True)
    checkpoint=torch.load(ROOT/"model.pt",weights_only=True)
    model.load_state_dict(checkpoint["state"])
    cs,ct=assess(model,cal,xc)
    outcome=calibration(cs,ct)
    write(ROOT/"training.json",dict(history=hist,selected_epoch=checkpoint["epoch"],gpu=torch.cuda.get_device_name(),
           trainable=sum(p.numel() for p in model.parameters()),changed_tensors=[n for n,p in model.named_parameters() if not torch.equal(initial[n],p)],
           updates=384,calibration=outcome,calibration_images=len(ct),calibration_closed_top1=int((cs.argmax(1)==ct).sum())))
    write(ROOT/"frozen.json",dict(files={n:digest(ROOT/n) for n in ["runtime.py","train.py","plan.json","training.json","model.pt"]},
          gate=outcome["gate"],test_used=False,app_applied=False))
    print("frozen",best,outcome,flush=True)


if __name__=="__main__":
    main()
