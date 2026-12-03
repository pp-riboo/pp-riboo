"""Train a GPU verifier on v52's highest-scoring incorrect IDs and shape evidence."""
from collections import Counter
import argparse
from runtime54 import HERE, PARENT, prior, torch, F, read, write, digest, extract, bank_features, Verifier


def prepare(rows, extractor, metric, parts=None):
    photos=[r for r in rows if r["domain"]=="photo"]
    renders=[r for r in rows if r["domain"]=="render"]
    names=parts or sorted({r["part_id"] for r in renders})
    banks=[[i for i,r in enumerate(renders) if r["part_id"]==name] for name in names]
    if min(map(len,banks))<2:
        raise ValueError("Each catalogue ID requires at least two CAD views")
    q,qs=extract(photos,extractor)
    g,gs=extract(renders,extractor)
    features=bank_features(metric,q,qs,g,gs,banks)
    truth=torch.tensor([names.index(r["part_id"]) if r["part_id"] in names else -1 for r in photos],device=q.device)
    return features,truth,photos,names


def counts(scores,truth,gate):
    pred,accept=prior.policy(scores,gate)
    known=truth>=0
    other=scores[known].clone()
    other.scatter_(1,truth[known,None],-3)
    _,off=prior.policy(other,gate)
    return dict(photos=len(truth),known=int(known.sum()),other=int((~known).sum()),
        top1=int(((pred==truth)&known).sum()),correct=int(((pred==truth)&accept&known).sum()),
        wrong=int(((pred!=truth)&accept&known).sum()),held=int((~accept&known).sum()),
        unknown_false_accept=int((accept&~known).sum()),known_id_removed_false_accept=int(off.sum()))


def calibrate(scores,truth):
    # Match v52's operating-point selection rule, its entire search grid, and
    # its family split. The legacy comparator retains its shipped threshold.
    from train52_for_v54 import calibration
    return calibration(scores,truth)["gate"]


def bind_calibration():
    import importlib.util, sys
    spec=importlib.util.spec_from_file_location("train52_for_v54",PARENT/"train.py")
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)


def train():
    assert not (HERE/"frozen.json").exists() and not (HERE/"model.pt").exists()
    prior.parent.setup(5407)
    bind_calibration()
    data_plan=read(PARENT/"plan.json")
    rows=prior.catalog("train")
    extra=read(HERE/"additional.json") if (HERE/"additional.json").exists() else []
    rows.extend(r for r in extra if r["split"]=="train")
    dev=prior.catalog("dev")
    roles={"train":rows,"selection":[r for r in dev if r["canonical_family"] in data_plan["selection_families"]],
          "calibration":[r for r in dev if r["canonical_family"] in data_plan["calibration_families"]]}
    families={k:{r["canonical_family"] for r in v} for k,v in roles.items()}
    assert not families["train"]&(families["selection"]|families["calibration"])
    assert not families["selection"]&families["calibration"]
    plan=dict(source="MOST classification CC BY 4.0",prior=digest(PARENT/"frozen.json"),
              epochs=24,seed=5407,batch=48,lr=.0015,hard_negatives=5,score_delta=.22,
              choose="Highest selection top1 then MRR; fixed search, earlier wins ties",
              calibration="v52 calibration families and grid; <=10% false accepts with actual ID removed",
              tests="legacy 15 families, eight prespecified new families if acquired, external BrickInspector crops",
              additional_data_sha256=digest(HERE/"additional.json") if extra else None,
              domains={k:dict(Counter(r["domain"] for r in v)) for k,v in roles.items()},
              families={k:sorted(s) for k,s in families.items()})
    write(HERE/"plan.json",plan)
    extractor=prior.Extractor()
    metric,parent_gate=prior.load_metric()
    blocks={}
    for role,records in roles.items():
        print("extract",role,len(records),flush=True)
        blocks[role]=prepare(records,extractor,metric)
    x,truth,photos,names=blocks["train"]
    model=Verifier(x.shape[-1]).cuda()
    model.mean.copy_(x.mean((0,1)));model.scale.copy_(x.flatten(0,1).std(0).clamp_min(.025))
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    old=x[:,:,0].clone()
    old.scatter_(1,truth[:,None],-100)
    rivals=old.topk(5,dim=1).indices
    opt=torch.optim.AdamW(model.parameters(),lr=plan["lr"],weight_decay=.005)
    best=(-1,-1.);saved=None;history=[];steps=0
    for epoch in range(1,plan["epochs"]+1):
        model.train();losses=[]
        for b in torch.randperm(len(truth),device=x.device).split(plan["batch"]):
            s=model(x[b]);target=truth[b]
            pos=s.gather(1,target[:,None]);hard=s.gather(1,rivals[b])
            loss=F.cross_entropy(s/.075,target) + .4*F.softplus((hard-pos+.035)/.10).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step();steps+=1;losses.append(float(loss))
        model.eval()
        with torch.no_grad():
            val,vt,*_=blocks["selection"];s=model(val)
            ranks=1+(s>s.gather(1,vt[:,None])).sum(1)
            select=(int((s.argmax(1)==vt).sum()),float(ranks.float().reciprocal().mean()))
        if select>best:
            best=select
            saved=dict(epoch=epoch,state={n:p.detach().cpu().clone() for n,p in model.state_dict().items()},dim=x.shape[-1])
        history.append(dict(epoch=epoch,loss=sum(losses)/len(losses),select_top=select[0],select_mrr=select[1]))
    assert saved
    model.load_state_dict(saved["state"]);model.eval()
    with torch.no_grad():
        xc,ct,*_=blocks["calibration"]
        gate=calibrate(model(xc),ct)
        dev_metrics={r:dict(v52=counts(z[:,:,0],t,parent_gate),v54=counts(model(z),t,gate))
                     for r,(z,t,*_) in blocks.items() if r!="train"}
    changed=[n for n,p in model.named_parameters() if not torch.equal(before[n],p)]
    assert changed
    torch.save(saved,HERE/"model.pt")
    write(HERE/"training.json",dict(history=history,steps=steps,gpu=torch.cuda.get_device_name(),
        train_photos=len(photos),train_ids=len(names),hard_pairs=len(photos)*5,selected_epoch=saved["epoch"],
        changed=changed,trainable=sum(p.numel() for p in model.parameters()),dev=dev_metrics))
    write(HERE/"frozen.json",dict(files={n:digest(HERE/n) for n in ("train.py","runtime54.py","model.pt","plan.json","training.json")},
          gate=gate,v52_gate=parent_gate,evaluation_read=False,app_applied=False))
    print("frozen",best,"gate",gate,dev_metrics,flush=True)


def evaluate():
    assert not (HERE/"evaluation.json").exists()
    lock=read(HERE/"frozen.json")
    assert all(digest(HERE/n)==sha for n,sha in lock["files"].items())
    plan=read(HERE/"plan.json")
    prior.parent.setup(5407)
    ck=torch.load(HERE/"model.pt",weights_only=True,map_location="cpu")
    model=Verifier(ck["dim"]).cuda().eval()
    model.load_state_dict(ck["state"])
    extractor=prior.Extractor()
    metric,pg=prior.load_metric()
    tests={"legacy":prior.catalog("test")}
    if plan["additional_data_sha256"]:
        assert digest(HERE/"additional.json")==plan["additional_data_sha256"]
        tests["fresh_families"]=[r for r in read(HERE/"additional.json") if r["split"]=="fresh"]
    cross=read(PARENT/"cross-data.json")
    tests["external_known_boxes"]=[dict(r,domain=domain,part_id=r["part"],root=PARENT.name) for domain,key in (
        ("photo","items"),("render","refs")) for r in cross[key]]
    out={}
    with torch.inference_mode():
        for group,rows in tests.items():
            parts=None
            if group=="external_known_boxes":
                parts=read(PARENT/"cross-plan.json")["prescribed_ids"]
            else:
                prohibited=set().union(*map(set,plan["families"].values()))
                assert not {r["canonical_family"] for r in rows} & prohibited
            x,t,photos,names=prepare(rows,extractor,metric,parts)
            scores=model(x)
            subgroups={group:torch.arange(len(t),device=t.device)}
            if group=="legacy":
                for source in ("parts_v47","v52_parts"):
                    subgroups[f"legacy_{source}"] = torch.tensor([i for i,r in enumerate(photos) if r["root"]==source],device=t.device)
            for tag,indices in subgroups.items():
                out[tag]=dict(v52=counts(x[indices,:,0],t[indices],pg),v54=counts(scores[indices],t[indices],lock["gate"]))
            print(group,out[group],flush=True)
            write(HERE/(group+"-scores.json"),dict(catalog=names,queries=[
                dict(input_sha256=r["sha256"],catalog_truth=r["part_id"],v52=a,v54=b)
                for r,a,b in zip(photos,x[:,:,0].tolist(),scores.tolist())]))
    write(HERE/"evaluation.json",dict(freeze_sha256=digest(HERE/"frozen.json"),groups=out,
        scope="one supplied part crop, not detection or in-assembly identity correction; prior corpus used in earlier evaluations",
        evaluated_after_freeze=True,app_applied=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("train","evaluate"));args=p.parse_args()
    {"train":train,"evaluate":evaluate}[args.mode]()
