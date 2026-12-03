"""Same initial weights and batches, with or without the real before/after ranking loss."""
from collections import Counter
import time

import torch
from torch.nn import functional as F

from network import HERE,R,LABELS,Evidence,digest,peak,read,route,write_json


def dataset():
    records,pairs = [],[]
    matrix = {}
    for name in ("base","extra"):
        meta = read(HERE/(name+"-rows.json"))
        chunk = torch.load(HERE/(name+".pt"),map_location="cpu",weights_only=True)
        assert chunk["rows_sha"]==digest(HERE/(name+"-rows.json"))
        for row in meta["pairs"]:
            pairs.append({**row,"indices":[i+len(records) for i in row["indices"]]})
        records.extend(meta["rows"])
        for k,v in chunk["tensors"].items():
            matrix.setdefault(k,[]).append(v)
    data = {k:torch.cat(v).cuda() for k,v in matrix.items()}
    data["labels"] = torch.tensor([LABELS.index(r["label"]) if r["label"] in LABELS else -1 for r in records],device="cuda")
    data["exhaustive"] = torch.tensor([r["source"] in {"mobilebrick","most_household"} for r in records],device="cuda")
    return records,pairs,data


def inputs(data,idx):
    return [data[k][idx] for k in ("early","middle","valid","prior")]


def average(items):
    return sum(items)/len(items) if items else 0.


@torch.no_grad()
def development(net,rows,pairs,data):
    indices = [i for i,r in enumerate(rows) if r["split"]=="dev"]
    preds,loc = {},{}
    for start in range(0,len(indices),24):
        idx = indices[start:start+24]
        logp,heat,_ = net(*inputs(data,idx))
        selected = route(logp.exp()).tolist()
        local = peak(heat,data["region"][idx]).tolist()
        for i,d,s in zip(idx,selected,local,strict=True):
            preds[i],loc[i]=d,s
    parent = dict(zip(indices,route(data["prior"][indices]).tolist()))
    small = [i for i in indices if rows[i]["label"]=="lego" and rows[i]["area"] is not None and rows[i]["area"]<=.10]
    assert small
    small_recall = average([preds[i]==1 for i in small])
    old_recall = average([parent[i]==1 for i in small])
    stats = {}
    for kind in ["origami","stapler","sharpener"]:
        subset = [i for i in indices if rows[i]["source"]=="control-"+kind]
        if not subset:
            raise RuntimeError("Missing development controls: "+kind)
        label = 0 if kind=="origami" else 2
        stats[kind] = dict(n=len(subset),as_lego=average([preds[i]==1 for i in subset]),
            old_as_lego=average([parent[i]==1 for i in subset]),accepted_correct=average([preds[i]==label for i in subset]))
    dev_pairs = [r for r in pairs if r["split"]=="dev"]
    ordering = average([loc[r["indices"][0]]>loc[r["indices"][1]] for r in dev_pairs])
    penalty = max(0.,old_recall-small_recall-.05) + average([max(0.,v["as_lego"]-v["old_as_lego"]) for v in stats.values()])
    utility = (.40*small_recall+.20*(1-average([v["as_lego"] for v in stats.values()]))
               +.25*average([v["accepted_correct"] for v in stats.values()])+.15*ordering)
    return (-round(penalty,6),round(utility,6)),dict(small=len(small),small_recall=small_recall,old_small_recall=old_recall,
        controls=stats,region_order=ordering,dev_pairs=len(dev_pairs))


def get_batches(rows,pairs):
    main = [i for i,r in enumerate(rows) if r["split"]=="train" and "pair" not in r and not r["source"].startswith("control-")]
    controls = [i for i,r in enumerate(rows) if r["split"]=="train" and r["source"].startswith("control-")]
    positive = [i for i in main if rows[i]["label"]=="lego" and rows[i]["boxes"]]
    tr_pairs = [r for r in pairs if r["split"]=="train"]
    def sampler(indices,keys):
        counts = Counter(keys)
        w = torch.tensor([1/counts[k] for k in keys],dtype=torch.float32)
        return lambda n,g:[indices[j] for j in torch.multinomial(w,n,replacement=True,generator=g).tolist()]
    samples = [sampler(main,[rows[i]["source"] for i in main]),sampler(controls,[rows[i]["kind"] for i in controls]),
               sampler(positive,[rows[i]["source"] for i in positive]),sampler(tr_pairs,[r["group"] for r in tr_pairs])]
    generator = torch.Generator().manual_seed(5607)
    for _ in range(16*40):
        base = samples[0](18,generator)+samples[1](9,generator)+samples[2](5,generator)
        pair_rows = samples[3](4,generator)
        yield base + [i for p in pair_rows for i in p["indices"]], pair_rows


def objective(logp,heat,lego,data,idx,pairs,use_ranking):
    labels = data["labels"][idx]
    valid = data["valid"][idx]
    region = data["region"][idx]&valid
    selected = labels>=0
    loss = F.nll_loss(logp[selected],labels[selected])
    inside = peak(heat,region)
    present = (labels==1)&region.flatten(1).any(1)
    loss += .30*F.softplus(-inside[present]).mean()
    # Only unambiguous image-wide negatives carry a global negative label.
    negatives = ((labels==0)|(labels==2))
    loss += .15*F.softplus(peak(heat,valid)[negatives]).mean()
    allowed = (F.max_pool2d(region[:,None].float(),7,stride=1,padding=3)[:,0]>0)
    exterior = valid&~allowed
    ex = data["exhaustive"][idx]&exterior.flatten(1).any(1)
    if ex.any():
        loss += .15*F.softplus(peak(heat,exterior)[ex]).mean()
    # Both arms train cleared local regions as local negatives, even if the
    # removed object is still visible elsewhere in the image.
    start = len(idx)-2*len(pairs)
    positive,negative = slice(start,None,2),slice(start+1,None,2)
    loss += .30*F.softplus(inside[negative]).mean()
    if use_ranking:
        loss += .45*F.softplus(1.5-inside[positive]+inside[negative]).mean()
        whole = torch.tensor([p["scope"]=="whole" for p in pairs],device=heat.device)
        if whole.any():
            loss += .30*F.softplus(1.-lego[positive][whole]+lego[negative][whole]).mean()
    return loss


def fit(arm,rows,pairs,data):
    torch.manual_seed(5607)
    net = Evidence().cuda()
    initial = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.004)
    best = None
    history = []
    batches = get_batches(rows,pairs)
    start = time.monotonic()
    for epoch in range(1,17):
        net.train()
        losses=[]
        for _ in range(40):
            idx,matched = next(batches)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logp,heat,lego = net(*inputs(data,idx))
            loss = objective(logp.float(),heat.float(),lego.float(),data,idx,matched,arm=="paired")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append(loss.item())
        net.eval()
        rank,stats = development(net,rows,pairs,data)
        if best is None or rank>best:
            best,chosen=rank,epoch
            checkpoint={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        history.append(dict(epoch=epoch,loss=average(losses),selection=rank,development=stats))
        print(arm,"epoch",epoch,"development",rank,flush=True)
    torch.save(checkpoint,HERE/(arm+".pt"))
    return dict(epoch=chosen,updates=640,trainable_parameters=sum(p.numel() for p in net.parameters()),
        changed_tensors=sum(not torch.equal(v,initial[k]) for k,v in checkpoint.items()),seconds=round(time.monotonic()-start,2),history=history)


def main():
    if (HERE/"frozen.json").exists() or not torch.cuda.is_available():
        raise RuntimeError("Need an unfrozen run and CUDA")
    rows,pairs,data = dataset()
    results = {arm:fit(arm,rows,pairs,data) for arm in ("endpoints","paired")}
    write_json(HERE/"training.json",dict(gpu=torch.cuda.get_device_name(),results=results))
    files = ["protocol.json","network.py","prepare.py","fit.py","score.py","intervention.py",
             "base-rows.json","extra-rows.json","endpoints.pt","paired.pt","training.json"]
    write_json(HERE/"frozen.json",dict(files={n:digest(HERE/n) for n in files},
        parent_sha256=digest(R/"category_v55/frozen.json"),inputs={s:digest(R/s/"manifest.json") for s in
        ("category_v55","category_v56_controls","category_v56_pairs")},app_applied=False))


if __name__=="__main__":
    main()
