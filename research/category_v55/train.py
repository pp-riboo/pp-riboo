"""Optimize the paired-region classifier on CUDA using only fit/development data."""
from collections import Counter, defaultdict
import os
import time
os.environ.update(WANDB_MODE="disabled", HF_HUB_OFFLINE="1", DO_NOT_TRACK="1")
import torch
from torch.nn import functional as F

from router import HERE,R,LABELS,PairedRouter,WholeRouter,digest,measures,predict_probs,read,route,write_json


def weights(rows):
    sizes = Counter((r["label"],r["source"]) for r in rows)
    sums = defaultdict(float)
    for (label,_), n in sizes.items():
        sums[label] += n**.5
    return [1/(sizes[r["label"],r["source"]]**.5 * sums[r["label"]]) for r in rows]


def dev_rank(rows, result, ref, predictions):
    increases = sum(max(0,result["by_class"][c]["accepted_wrong"]-ref["by_class"][c]["accepted_wrong"])
                    for c in ("origami","other"))
    grouped = defaultdict(list)
    for r,p in zip(rows,predictions,strict=True):
        if r["bbox"]:
            grouped[r["source"]].append(p==1)
    paired = sum(sum(values)/len(values) for values in grouped.values())/len(grouped)
    errors = sum(result["by_class"][c]["accepted_wrong"] for c in ("origami","other"))
    return (-increases,paired,-errors,result["macro_recall"])


def fit(use_pairs):
    if (HERE/"frozen.json").exists() or not torch.cuda.is_available():
        raise RuntimeError("Run needs an unfrozen experiment and a local CUDA device")
    start = time.monotonic()
    torch.manual_seed(5531)
    data = read(HERE/"manifest.json")["rows"]
    pack = torch.load(HERE/"features.pt",map_location="cuda",weights_only=True)
    assert pack["manifest_sha"] == digest(HERE/"manifest.json")
    views,gold,linear,tuned = [pack[k].float() for k in ("views","gold","linear","tuned")]
    pos = pack["positives"].bool()
    labels = torch.tensor([LABELS.index(r["label"]) for r in data],device="cuda")
    paired = torch.tensor([bool(r["bbox"]) for r in data],device="cuda")
    train,dev = [[i for i,r in enumerate(data) if r["split"]==s] for s in ("train","dev")]
    train_idx = torch.tensor(train, device="cuda")
    train_w = torch.tensor(weights([data[i] for i in train]),device="cuda")
    truth = labels[dev]
    dev_rows = [data[i] for i in dev]
    refs = {}
    for name, raw in (("v54_linear",linear),("v54_tuned",tuned)):
        p = raw[dev].softmax(1)
        refs[name] = measures(truth,p.argmax(1),route(p))
    model = (PairedRouter() if use_pairs else WholeRouter()).cuda()
    init_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if use_pairs:
        with torch.no_grad():
            model.fuse.weight.fill_(.5)
            model.fuse.bias.zero_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0009,weight_decay=.008)
    sampler = torch.Generator(device="cuda").manual_seed(5531)
    best = None
    history = []
    steps = 0
    for epoch in range(1,17):
        model.train()
        losses = []
        idxs = train_idx[torch.multinomial(train_w,len(train),replacement=True,generator=sampler)]
        for idx in idxs.split(48):
            logits,local,pooled = model(views[idx])
            loss = F.cross_entropy(logits,labels[idx],label_smoothing=.035)
            is_pair = paired[idx]
            if use_pairs and is_pair.any():
                gold_vec = model.adapt(gold[idx][is_pair])
                crop_logit = model.local(gold_vec).flatten()
                loss += .30*F.softplus(-crop_logit).mean()
                matched = pos[idx] & is_pair[:,None]
                if matched.any():
                    loss += .16*F.softplus(-local[matched]).mean()
                loss += .20*(1-F.cosine_similarity(pooled[is_pair],gold_vec.detach(),dim=1)).mean()
            control = labels[idx] != 1
            if use_pairs and control.any():
                hard_local = local[control].topk(2,dim=1).values
                loss += .28*F.softplus(hard_local).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
            steps += 1
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            probs = predict_probs(model,views[dev],linear[dev],tuned[dev])
            decisions = route(probs)
            result = measures(truth,probs.argmax(1),decisions)
        rank = dev_rank(dev_rows,result,refs["v54_tuned"],decisions.tolist())
        history.append(dict(epoch=epoch,loss=sum(losses)/len(losses),rank=rank,metrics=result))
        if best is None or rank > best:
            best = rank
            chosen = epoch
            selected = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print("epoch",epoch,"development rank",rank,flush=True)
    torch.save(selected,HERE/("paired.pt" if use_pairs else "whole.pt"))
    changed = sum(not torch.equal(v,init_weights[k]) for k,v in selected.items())
    report = dict(gpu=torch.cuda.get_device_name(),updates=steps,epochs=16,selected_epoch=chosen,
        parameters=sum(p.numel() for p in model.parameters()),changed_tensors=changed,
        head_training_seconds=round(time.monotonic()-start,2),development_baselines=refs,history=history)
    return report


def main():
    write_json(HERE/"training.json",dict(whole=fit(False),paired=fit(True)))
    names = ["protocol.json","manifest.json","data.py","router.py","train.py","evaluate.py","paired.pt","whole.pt","training.json"]
    write_json(HERE/"frozen.json",dict(files={n:digest(HERE/n) for n in names},parent_lock=digest(R/"category_v54/frozen.json"),
        v54_router=digest(R/"category_v54/model.py"),upstream_manifests={d:digest(R/d/"manifest.json") for d in
        ("category_v55_controls","category_v55_pairs","category_v54")},used_external_for_selection=False,app_applied=False))


if __name__ == "__main__":
    main()
