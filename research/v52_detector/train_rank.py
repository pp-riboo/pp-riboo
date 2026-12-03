"""Learn same-box target identity and same-target region ranking on real and mixed scenes."""
from collections import defaultdict, Counter
from runtime52 import ROOT, RESEARCH, np, torch, F, Ranker, read, write, sha, setup


def predictions(rows,scores,gate,prefix=False):
    peaks=[];correct=[];accepted=[];present=[]
    for r in rows:
        start,end=r["start"],r["start"]+r["base_count"] if prefix else r["end"]
        values=scores[start:end]
        index=int(np.argmax(values)) if len(values) else None
        peak=float(values[index]) if index is not None else -1.
        peaks.append(peak);correct.append(bool(index is not None and r["quality"][index]>=.5))
        accepted.append(peak>=gate);present.append(r["present"])
    return tuple(np.asarray(a) for a in (peaks,correct,accepted,present))


def metrics(rows,scores,gate,prefix=False):
    peaks,correct,accepts,present=predictions(rows,scores,gate,prefix)
    return dict(requests=len(rows),present=int(present.sum()),top_correct=int(correct.sum()),
                correct=int((correct&accepts).sum()),wrong=int((~correct&accepts).sum()),
                held=int((~accepts).sum()),candidate_available=sum((r["best_before"] if prefix else r["best_after"])>=.5 for r in rows))


def selection_measure(rows,scores):
    result=[]
    for label in ("real","composite","real_multi_assembly"):
        group=[r for r in rows if r["domain"]==label or (label=="composite" and r["domain"].startswith("synthetic"))]
        if not group: continue
        peaks,correct,_,present=predictions(group,scores,0.)
        # AP normalized to all target-present requests so missing proposals count.
        value=0.
        for score in np.unique(peaks[correct]):
            value+=np.sum(correct&(peaks==score))*np.mean(correct[peaks>=score])
        result.append(float((correct.sum()+value)/(2*max(1,present.sum()))))
    return float(np.mean(result))


def choose_gate(rows,scores,budget):
    peaks,correct,_,_=predictions(rows,scores,0.)
    values=sorted(set(float(v) for v in peaks if v>=0))
    options=[0.]+[(a+b)*.5 for a,b in zip(values,values[1:])]+[1.00001]
    eligible=[]
    for g in options:
        accepts=peaks>=g
        hit=int((correct&accepts).sum());wrong=int((~correct&accepts).sum())
        if wrong<=budget:
            eligible.append((hit,-wrong,g))
    return max(eligible)[2]


def pack(rows,data):
    width=max(r["end"]-r["start"] for r in rows)
    shape=(len(rows),width)
    indices=torch.zeros(shape,dtype=torch.long,device="cuda")
    valid=torch.zeros(shape,dtype=torch.bool,device="cuda")
    pairs=[]
    by_scene=defaultdict(list)
    for idx,r in enumerate(rows):
        start,end=r["start"],r["end"]
        n=end-start
        indices[idx,:n]=torch.arange(start,end,device="cuda")
        valid[idx,:n]=data["usable"][start:end]
        by_scene[r["scene"]].append(r)
    for same in by_scene.values():
        for r in same:
            if not r["present"]:continue
            for other in same:
                if other is r:continue
                selected=np.flatnonzero((r["quality"]>=.5) & (other["quality"]<.25))
                pairs.extend((r["start"]+int(i),other["start"]+int(i)) for i in selected)
    return indices,valid,torch.tensor(pairs,dtype=torch.long,device="cuda")


def loss(model,x,indices,valid,quality,others):
    logits=model(x[indices])
    pos=valid & (quality[indices]>=.5)
    neg=valid & ~pos
    terms=[]
    for masks,sgn in ((pos,-1),(neg,1)):
        terms.append((F.softplus(logits*sgn)*masks).sum(1)/masks.sum(1).clamp_min(1))
    bce=((terms[0]+terms[1])/(pos.any(1).float()+neg.any(1).float()).clamp_min(1))[valid.any(1)].mean()
    p=logits.masked_fill(~pos,-1e4).max(1).values
    def compare(negatives):
        eligible=pos.any(1)&negatives.any(1)
        if not eligible.any():return logits.sum()*0
        n=logits.masked_fill(~negatives,-1e4).topk(3,dim=1).values
        return (F.softplus(.5+n-p[:,None])*(n>-1e3))[eligible].sum()/((n>-1e3)[eligible].sum().clamp_min(1))
    return bce+.7*compare(neg)+.7*compare(neg&(others[indices]>=.5))


def main():
    assert not (ROOT/"frozen.json").exists()
    setup(5203)
    lock=read(ROOT/"rank-data-lock.json")
    for n,h in lock["files"].items():assert sha(ROOT/n)==h
    policy=read(ROOT/"protocol.json")
    data=torch.load(ROOT/"rank-data.pt",map_location="cuda",weights_only=True)
    rows=read(ROOT/"rank-rows.json")
    extra=read(ROOT/"aux-lock.json")
    assert extra["train_only"] and not extra["used_for_proposal_coverage"]
    for name,digest in extra["files"].items():
        assert sha(ROOT/name)==digest
    offset=len(data["x"])
    additional=torch.load(ROOT/"aux-data.pt",map_location="cuda",weights_only=True)
    data={name:torch.cat((value,additional[name])) for name,value in data.items()}
    for r in read(ROOT/"aux-rows.json"):
        assert r["role"]=="train"
        rows.append(dict(r,start=r["start"]+offset,end=r["end"]+offset))
    for r in rows:
        r["quality"]=data["iou"][r["start"]:r["end"]].cpu().numpy()
    byrole={role:[r for r in rows if r["role"]==role] for role in ["train","selection","calibration"]}
    train=byrole["train"];sel=byrole["selection"];cal=byrole["calibration"]
    idx,valid,pairs=pack(train,data)
    assert len(pairs)>0
    x=data["x"]
    head=Ranker().cuda()
    initial={k:v.detach().cpu().clone() for k,v in head.named_parameters()}
    head.mean.copy_(x[idx][valid].mean(0));head.scale.copy_(x[idx][valid].std(0).clamp_min(.045))
    opt=torch.optim.AdamW(head.parameters(),lr=.0008,weight_decay=.002)
    ext=[i for i,r in enumerate(train) if r["domain"] in ("real_multi_assembly","training_only_manual_crop") and valid[i].any()]
    population=torch.cat((torch.arange(len(train)),torch.tensor(ext*min(6,max(1,50//max(1,len(ext)))),dtype=torch.long)))
    history=[];best=-1;steps=0
    for ep in range(1,29):
        head.train();losses=[]
        for b in population[torch.randperm(len(population))].split(32):
            value=loss(head,x,idx[b],valid[b],data["iou"],data["other_iou"])
            sample=pairs[torch.randint(len(pairs),(96,),device="cuda")]
            delta=head(x[sample[:,1]])-head(x[sample[:,0]])
            value=value+F.softplus(.4+delta).mean()
            opt.zero_grad(set_to_none=True);value.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
            opt.step();losses.append(float(value));steps+=1
        head.eval()
        with torch.inference_mode():scores=head(x).sigmoid().cpu().numpy()
        objective=selection_measure(sel,scores)
        history.append(dict(epoch=ep,train=float(np.mean(losses)),selection=objective))
        if objective>best:
            best=objective
            torch.save(dict(state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},epoch=ep),ROOT/"rank.pt")
    selected=torch.load(ROOT/"rank.pt",weights_only=True)
    head.load_state_dict(selected["state"]);head.eval()
    with torch.inference_mode():scores=head(x).sigmoid().cpu().numpy()
    oldscores=x[:,0].sigmoid().cpu().numpy()
    oldgate=read(RESEARCH/"target_v50_calibrated/frozen.json")["policy"]["gate"]
    budget=metrics(cal,oldscores,oldgate,True)["wrong"]
    gate=choose_gate(cal,scores,budget)
    summaries={}
    for key in ["selection","calibration"]:
        group=byrole[key]
        summaries[key]=dict(v52=metrics(group,scores,gate),
                            v50_scores_legacy_boxes=metrics(group,oldscores,oldgate,True),
                            by_domain={d:metrics([r for r in group if r["domain"]==d],scores,gate) for d in sorted({r["domain"] for r in group})})
    changed=[k for k in initial if not torch.equal(initial[k],selected["state"][k])]
    assert len(changed)>0
    summary=dict(epochs=28,steps=steps,selected_epoch=selected["epoch"],gpu=torch.cuda.get_device_name(),history=history,
                 changed=changed,params=sum(v.numel() for v in head.parameters()),train_per_domain=Counter(r["domain"] for r in train),
                 train_queries_with_real_reference=sum(r["source_type"]=="photo_reference" for r in train),
                 train_verified_distractor_candidates=sum(r["verified_distractor_candidates"] for r in train),
                 same_box_correct_vs_wrong_CAD_or_reference_pairs=len(pairs),usable_candidates=int(valid.sum()),dev=summaries)
    write(ROOT/"rank-training.json",summary)
    names=["runtime52.py","data52.py","detector_train.py","prepare_rank.py","train_rank.py","protocol.json",
           "detector-warmup.pt","warmup-training.json","detector.pt","final-training.json","rank-data-lock.json","aux-lock.json","rank.pt","rank-training.json"]
    write(ROOT/"frozen.json",dict(files={n:sha(ROOT/n) for n in names},policy=dict(gate=gate,v50_wrong_budget=budget),
          parent_v50=sha(RESEARCH/"target_v50_calibrated/frozen.json"),parent_v51=sha(RESEARCH/"real_v51/frozen.json"),
          test_read=False,app_applied=False))
    print("FROZEN",sha(ROOT/"frozen.json"),gate,summaries["calibration"],flush=True)

if __name__=="__main__":
    main()

