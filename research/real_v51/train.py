"""Learn how to rank and accept candidates from paired real-photo/CAD requests."""
import json
from collections import Counter
from pathlib import Path

from runtime51 import ROOT, RESEARCH, EvidenceHead, torch, np, F, read, sha
from common50 import setup, snap, write


def selected(rows, all_scores):
    maxima, correct = [], []
    for row in rows:
        section = slice(row["start"],row["end"])
        values = all_scores[section]
        if not len(values):
            maxima.append(-1.)
            correct.append(False)
            continue
        index = int(values.argmax())
        maxima.append(float(values[index]))
        correct.append(bool(row["quality"][index]>=.5))
    return np.asarray(maxima), np.asarray(correct)


def measures(rows,scores,gate):
    maxima, correct = selected(rows, scores)
    present = np.array([r["present"] for r in rows],bool)
    accepts = maxima>=gate
    return dict(requests=len(rows),positive_requests=int(present.sum()),raw_correct=int(correct.sum()),
                correct=int((accepts&correct).sum()),wrong=int((accepts&~correct).sum()),
                absent_wrong=int((accepts&~present).sum()),abstained=int((~accepts).sum()))


def bounded_gate(rows,scores,budget):
    maxima, correct = selected(rows, scores)
    ordered = sorted(set(maxima[maxima>=0]))
    gates = [0.] + [(a+b)/2 for a,b in zip(ordered,ordered[1:])] + [1.000001]
    options = []
    for gate in gates:
        accepted = maxima>=gate
        hit, wrong = int((accepted&correct).sum()), int((accepted&~correct).sum())
        if wrong<=budget:
            options.append((hit,-wrong,gate))
    return float(max(options)[-1])


def heldout_metric(rows,scores):
    values,correct = selected(rows,scores)
    if not correct.any():
        return 0.
    weighted = 0.
    for value in set(values[correct]):
        hit = ((values==value)&correct).sum()
        eligible = values>=value
        weighted += hit * correct[eligible].mean()
    return weighted / max(1,sum(r["present"] for r in rows))


def score_separation(rows, scores):
    maximum, correct = selected(rows,scores)
    available = maximum>=0
    positive = maximum[correct & available]
    negative = maximum[~correct & available]
    # AUROC compares every correct top candidate with every incorrect one.
    if len(positive) and len(negative):
        differences = positive[:,None]-negative[None,:]
        auc = float((differences>0).mean()+.5*(differences==0).mean())
    else:
        auc = None
    return dict(top_correct=len(positive),top_wrong=len(negative),
                top_choice_auroc=auc,
                correct_median=float(np.median(positive)) if len(positive) else None,
                wrong_median=float(np.median(negative)) if len(negative) else None)


def pack(rows,x,y):
    width = max(r["end"]-r["start"] for r in rows)
    data = x.new_zeros((len(rows),width,x.shape[-1]))
    real = torch.zeros(len(rows),width,dtype=torch.bool,device=x.device)
    labels = torch.zeros_like(real)
    for i,r in enumerate(rows):
        begin, end = r["start"],r["end"]
        n = end-begin
        data[i,:n] = x[begin:end]
        labels[i,:n] = y[begin:end]>=.5
        real[i,:n] = True
    return data,real,labels


def balanced_loss(model,x,valid,labels):
    logits = model(x)
    pos = labels & valid
    neg = ~labels & valid
    # Every request has the same total weight irrespective of the candidate count.
    positive = (F.softplus(-logits)*pos).sum(1) / pos.sum(1).clamp_min(1)
    negative = (F.softplus(logits)*neg).sum(1) / neg.sum(1).clamp_min(1)
    ntypes = pos.any(1).float()+neg.any(1).float()
    balanced = ((positive+negative) / ntypes.clamp_min(1))[valid.any(1)].mean()
    best_true = logits.masked_fill(~pos,-1e4).max(1).values
    best_wrong = logits.masked_fill(~neg,-1e4).max(1).values
    eligible = pos.any(1) & neg.any(1)
    within = F.softplus(best_wrong[eligible]-best_true[eligible]).mean() if eligible.any() else logits.sum()*0
    if pos.any() and neg.any():
        cross = F.softplus(best_wrong[neg.any(1)][None,:]-best_true[pos.any(1)][:,None]).mean()
    else:
        cross = logits.sum()*0
    return balanced + .5*within + .75*cross


def main():
    if (ROOT/"frozen.json").exists():
        raise RuntimeError("Existing research result is frozen")
    setup(5102)
    plan=read(ROOT/"training-plan.json")
    for name,digest in plan["sources"].items():
        assert sha(ROOT/name)==digest
    lock=read(ROOT/"data-lock.json")
    for name,digest in lock["files"].items():
        assert sha(ROOT/name)==digest
    rows=read(ROOT/"rows.json")
    data=torch.load(ROOT/"data.pt",weights_only=True)
    if plan["extra"]:
        for name,digest in plan["extra"].items():
            assert sha(ROOT/name)==digest
        extra = torch.load(ROOT/"extra.pt",weights_only=True)
        offset = len(data["x"])
        for row in read(ROOT/"extra-rows.json"):
            assert row["role"]=="train" and not row["present"]
            rows.append(dict(row,start=row["start"]+offset,end=row["end"]+offset))
        data = {k:torch.cat([v,extra[k]]) for k,v in data.items()}
    x,y = data["x"].cuda(),data["iou"].cuda()
    for row in rows:
        row["quality"] = data["iou"][row["start"]:row["end"]].numpy()
    splits = {role:[r for r in rows if r["role"]==role] for role in ["train","selection","calibration"]}
    tr = [r for r in splits["train"] if r["end"]>r["start"]]
    inputs,valid,labels = pack(tr,x,y)
    selection_x = []
    selection_rows = []
    cursor = 0
    for row in splits["selection"]:
        values = x[row["start"]:row["end"]]
        selection_x.append(values)
        selection_rows.append(dict(row,start=cursor,end=cursor+len(values)))
        cursor+=len(values)
    selection_x = torch.cat(selection_x)
    head = EvidenceHead(x.shape[-1]).cuda()
    initial = snap(head)
    mean,scale = inputs[valid].mean(0),inputs[valid].std(0).clamp_min(.035)
    head.center.copy_(mean)
    head.scale.copy_(scale)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0005)
    history, best, steps = [],-1,0
    for epoch in range(1,37):
        head.train()
        losses=[]
        for batch in torch.randperm(len(tr),device="cuda").split(32):
            loss = balanced_loss(head,inputs[batch],valid[batch],labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
            optimizer.step()
            losses.append(float(loss.item()))
            steps+=1
        with torch.inference_mode():
            head.eval()
            scores = head(selection_x).sigmoid().cpu().numpy()
        objective = heldout_metric(selection_rows,scores)
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),selection_top_ap_times_recall=objective))
        if objective>best:
            best=objective
            torch.save(dict(state=snap(head),dimension=x.shape[-1],epoch=epoch),ROOT/"model.pt")
    torch.save(dict(state=snap(head),dimension=x.shape[-1],epoch=epoch),ROOT/"last.pt")
    ck=torch.load(ROOT/"model.pt",weights_only=True)
    head.load_state_dict(ck["state"])
    with torch.inference_mode():
        head.eval()
        scores=head(x).sigmoid().cpu().numpy()
    old=data["v50"].numpy()
    calibrated=splits["calibration"]
    v50gate=read(RESEARCH/"target_v50_calibrated/frozen.json")["policy"]["gate"]
    budget=measures(calibrated,old,v50gate)["wrong"]
    gate=bounded_gate(calibrated,scores,budget)
    control=bounded_gate(calibrated,old,budget)
    summary={}
    for role in ["selection","calibration"]:
        part=splits[role]
        summary[role]=dict(v51=measures(part,scores,gate),v50=measures(part,old,v50gate),
                           v50_control=measures(part,old,control),
                           v51_separation=score_separation(part,scores),
                           v50_separation=score_separation(part,old))
    changed=[name for name,t in head.named_parameters() if not torch.equal(t.cpu(),initial[name])]
    summary["training"] = dict(epochs=36,selected_epoch=ck["epoch"],optimizer_steps=steps,
        gpu=torch.cuda.get_device_name(),head_parameters=sum(p.numel() for p in head.parameters()),
        changed_parameter_tensors=changed,feature_dimensions=x.shape[-1],
        request_counts={k:len(v) for k,v in splits.items()},
        real_train_source_photos=len({(r.get("domain","mobilebrick"),r["index"]) for r in splits["train"]}),
        positive_train_candidates=int(labels.sum()),negative_train_candidates=int((~labels&valid).sum()),
        training_positive_requests_with_no_good_candidate=sum(r["present"] and not np.any(r["quality"]>=.5)
            for r in splits["train"]),
        training_present_requests_with_good_and_bad_candidates=sum(r["present"] and
            np.any(r["quality"]>=.5) and np.any(r["quality"]<.5) for r in splits["train"]),
        synthetic_training_requests=0,frozen_backbones=["v49 reference","v50 query","v50 quality head"])
    write(ROOT/"history.json",history)
    write(ROOT/"development.json",summary)
    files=["runtime51.py","train.py","model.pt","last.pt","null.pt","training-plan.json",
           "data-lock.json","development.json","history.json"]
    write(ROOT/"frozen.json",dict(files={n:sha(ROOT/n) for n in files},v50_parent_freeze=sha(
        RESEARCH/"target_v50_calibrated/frozen.json"),evaluation_selection_sha256=sha(
        RESEARCH/"real_v51_eval/selection-frozen.json"),policy=dict(gate=gate,v50_control_gate=control,
        v50_original_gate=v50gate,calibration_wrong_budget=budget),app_applied=False,test_used=False))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
