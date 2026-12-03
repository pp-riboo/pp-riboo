"""Pre-registered four-candidate exploratory improvement, two CPU threads.
Existing data and results are read only. No fabricated labels, no test tuning.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import random
import time
import torch
from torch import nn
from PIL import Image

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "assembly_errors"
SEED = 20261128


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_module():
    spec = importlib.util.spec_from_file_location("assembly_improvement_predict", ROOT / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(labels, probabilities, normal_threshold=1.000001, error_threshold=1.000001):
    y = [int(v) for v in labels]
    p = [float(v) for v in probabilities]
    pred = [int(v >= .5) for v in p]
    c = [[0,0],[0,0]]
    decisions = []
    for truth, guess, probability in zip(y, pred, p):
        c[truth][guess] += 1
        decisions.append("normal_candidate" if guess == 0 and 1-probability >= normal_threshold else
                         "suspected_error" if guess == 1 and probability >= error_threshold else "uncertain")
    f1, recalls = [], []
    for k in range(2):
        actual, guessed = sum(c[k]), sum(row[k] for row in c)
        recall = c[k][k]/actual if actual else None
        f1.append(2*c[k][k]/(actual+guessed) if actual+guessed else 0)
        recalls.append(recall)
    errors, normals = sum(y), len(y)-sum(y)
    false_accept = sum(t == 1 and d == "normal_candidate" for t,d in zip(y,decisions))
    return {"samples": len(y), "normal_count": normals, "error_count": errors,
            "confusion_matrix": c, "macro_f1": sum(f1)/2,
            "balanced_accuracy": sum(recalls)/2 if None not in recalls else None,
            "error_recall": recalls[1], "normal_recall": recalls[0],
            "normal_false_alarm_rate": c[0][1]/normals if normals else None,
            "raw_error_to_normal_count": c[1][0],
            "normal_candidate_false_accept_count": false_accept,
            "normal_candidate_false_accept_rate": false_accept/errors if errors else None,
            "coverage": sum(d != "uncertain" for d in decisions)/len(y),
            "decision_counts": dict(Counter(decisions))}, decisions


def fit_linear(x, target, weights, alpha):
    mean = x.mean(0, keepdim=True)
    std = x.std(0, keepdim=True).clamp_min(.05)
    z = (x-mean)/std
    z = torch.cat([z, torch.ones((len(z),1))], 1).double()
    y = target.reshape(len(x), -1).double()
    w = weights.double() * len(x)
    regularizer = torch.eye(z.shape[1], dtype=torch.double)*alpha
    regularizer[-1,-1] = 0
    beta = torch.linalg.solve(z.T @ (z*w[:,None]) + regularizer, z.T @ (y*w[:,None]))
    return {"mean":mean, "std":std, "weight":beta[:-1].float(), "bias":beta[-1:].float()}


def balanced_weights(rows):
    counts = Counter((r["expected_state_id"],r["label"],r["participant"]) for r in rows)
    people = defaultdict(set)
    for r in rows:
        people[(r["expected_state_id"],r["label"])].add(r["participant"])
    weights = torch.tensor([1/(len(people)*len(people[(r["expected_state_id"],r["label"])])*counts[(r["expected_state_id"],r["label"],r["participant"])]) for r in rows])
    return weights/weights.sum()


def calibrate(y, raw):
    temps = [.5,.75,1.,1.5,2.,3.,4.]
    temperature = min(temps, key=lambda t:nn.functional.binary_cross_entropy_with_logits(2*raw/t,y.float()).item())
    prob = torch.sigmoid(2*raw/temperature)
    best_normal, best_error = (0,1.000001), (0,1.000001)
    for threshold in [i/100 for i in range(50,100)]+[.995,1.000001]:
        accepted = (prob < .5) & (1-prob >= threshold)
        correct = int((accepted & (y == 0)).sum())
        fa = int((accepted & (y == 1)).sum()) / max(1,int((y == 1).sum()))
        if fa <= .05 and correct >= 3 and correct > best_normal[0]:
            best_normal = (correct, threshold)
        accepted = (prob >= .5) & (prob >= threshold)
        n = int(accepted.sum())
        if n >= 3 and int((accepted & (y == 1)).sum())/n >= .8 and n > best_error[0]:
            best_error = (n,threshold)
    return temperature, best_normal[1], best_error[1]


def cluster_intervals(rows, probabilities, thresholds, seed=SEED):
    people = sorted({r["participant"] for r in rows})
    members = {p:[i for i,r in enumerate(rows) if r["participant"] == p] for p in people}
    rng = random.Random(seed)
    keys = ["macro_f1","error_recall","normal_false_alarm_rate","normal_candidate_false_accept_rate","coverage"]
    samples = {k:[] for k in keys}
    for _ in range(500):
        ix = [i for p in rng.choices(people,k=len(people)) for i in members[p]]
        m,_ = metrics([rows[i]["label"] for i in ix], [probabilities[i] for i in ix], *thresholds)
        for k in keys:
            if m[k] is not None:
                samples[k].append(m[k])
    return {"unit":"participant", "clusters":len(people), "resamples":500,
            "interpretation":"Descriptive only: very few participants and reused test; not deployment confidence",
            "percentile_95":{k:{"low":sorted(v)[int(.025*(len(v)-1))],"high":sorted(v)[int(.975*(len(v)-1))],"valid_resamples":len(v)} if v else None for k,v in samples.items()}}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if (out / "comparison.json").exists():
        raise ValueError("Frozen exploratory test comparison already exists; do not retune/re-evaluate")
    records = json.loads((OLD / "prepared/records.json").read_text())
    old_predictions = {r["path"]:r for r in json.loads((OLD / "results/predictions.json").read_text())}
    old_metrics = json.loads((OLD / "results/metrics.json").read_text())
    seen, assignment = {}, {}
    for r in records:
        path = (OLD/r["path"]).resolve()
        if not path.is_relative_to(OLD) or sha(path) != r["sha256"]:
            raise ValueError("Source image integrity violation")
        if assignment.setdefault(r["participant"],r["split"]) != r["split"]:
            raise ValueError("Participant leakage")
        if seen.setdefault(r["pixel_sha256"],r["split"]) != r["split"]:
            raise ValueError("Cross-split exact pixel duplicate")
    provenance = {"protocol_sha256":sha(ROOT / "protocol.json"), "records_sha256":sha(OLD / "prepared/records.json"),
                  "old_checkpoint_sha256":sha(OLD / "results/assembly-error-mobilenetv3.pt"),
                  "source_record_count":len(records), "new_images_downloaded":0,
                  "source_participant_assignments":assignment, "test_role":protocol["test_status"],
                  "sources":protocol["sources"], "training_script_sha256":sha(Path(__file__))}
    dump(out / "provenance.json", provenance)
    started = time.monotonic()
    module = local_module()
    old_state = torch.load(OLD / "results/assembly-error-mobilenetv3.pt", map_location="cpu", weights_only=True)
    network = module.encoder()
    network.load_state_dict(old_state["encoder"], strict=True)
    network.eval()
    for p in network.parameters():p.requires_grad=False
    y = torch.tensor([r["label"] for r in records])
    state = torch.tensor([r["expected_state_id"] for r in records])
    participant = torch.tensor([int(r["participant"]) for r in records])
    ix = {split:torch.tensor([i for i,r in enumerate(records) if r["split"] == split]) for split in ("train","val","test")}
    tr = ix["train"]
    train_rows = [records[i] for i in tr]
    weights = balanced_weights(train_rows)
    # Keep test features unavailable until validation-only candidate selection.
    development = torch.cat([ix["train"],ix["val"]])
    cache = {}
    def features(indices, size=224, boxes=None):
        result=[]
        with torch.inference_mode():
            for start in range(0,len(indices),24):
                batch=[]
                for index in indices[start:start+24].tolist():
                    with Image.open(OLD/records[index]["path"]) as image:
                        if boxes is not None:image=module.crop_image(image, boxes[index])
                        batch.append(module.transform(image,size))
                result.append(network(torch.stack(batch)))
        return torch.cat(result).clone()
    for size in (224,384):
        cache[size]=torch.zeros(len(records),576)
        cache[size][development]=features(development,size)
        print(f"development real features {size}: {len(development)}",flush=True)
    targets=[]
    area_by_split=defaultdict(list)
    for r in records:
        with Image.open(OLD/r["path"]) as image:w,h=image.size
        x,b_y,bw,bh = r["bbox"]
        targets.append([(x+bw/2)/w,(b_y+bh/2)/h,bw/w,bh/h])
        area_by_split[r["split"]].append(bw*bh/(w*h))
    box_targets=torch.tensor(targets)
    box_regressor=fit_linear(cache[224][tr],box_targets[tr],weights,protocol["bbox_alpha"])
    predicted_boxes={i:module.box_coordinates(v) for i,v in zip(development.tolist(),module.linear_predict(cache[224][development],box_regressor))}
    crop_features=torch.zeros(len(records),576)
    crop_features[development]=features(development,boxes=predicted_boxes)
    normal_idx=tr[y[tr]==0]
    reference=torch.zeros(len(records),4)
    reference[tr]=module.reference_features(cache[224][tr],state[tr],cache[224][normal_idx],state[normal_idx],participant[tr],participant[normal_idx])
    reference[ix["val"]]=module.reference_features(cache[224][ix["val"]],state[ix["val"]],cache[224][normal_idx],state[normal_idx])
    base={"balanced_ridge224":cache[224],"balanced_ridge384":cache[384],"normal_reference224":reference,"predicted_crop224":crop_features}
    candidates, classifiers={},{}
    for name in protocol["candidate_ids"]:
        values=torch.cat([base[name],module.state_features(state)],1)
        alpha=protocol["normal_reference_ridge_alpha"] if name=="normal_reference224" else protocol["ridge_alpha"]
        linear=fit_linear(values[tr],2*y[tr]-1,weights,alpha)
        classifiers[name]=linear
        raw=module.linear_predict(values[ix["val"]],linear).flatten()
        m,_=metrics(y[ix["val"]].tolist(),torch.sigmoid(2*raw).tolist())
        eligible=m["normal_recall"]>=.5 and m["error_recall"]>=.5
        candidates[name]={"validation":m,"selection_eligible":eligible,"linear_parameters":linear["weight"].numel()+linear["bias"].numel()}
        print(name,json.dumps(candidates[name]),flush=True)
    order=protocol["candidate_ids"]
    chosen=max(order,key=lambda n:(candidates[n]["selection_eligible"],candidates[n]["validation"]["macro_f1"],candidates[n]["validation"]["balanced_accuracy"],-order.index(n)))
    selection={"chosen":chosen,"candidates":candidates,"test_used_for_selection":False,"protocol_sha256":provenance["protocol_sha256"]}
    dump(out / "selection.json",selection)
    # Candidate is now frozen. Only now extract the old reused test photos.
    if chosen in ["balanced_ridge224","normal_reference224","predicted_crop224"]:
        cache[224][ix["test"]]=features(ix["test"],224)
    else:cache[384][ix["test"]]=features(ix["test"],384)
    if chosen=="normal_reference224":
        reference[ix["test"]]=module.reference_features(cache[224][ix["test"]],state[ix["test"]],cache[224][normal_idx],state[normal_idx])
    elif chosen=="predicted_crop224":
        predicted_boxes.update({i:module.box_coordinates(v) for i,v in zip(ix["test"].tolist(),module.linear_predict(cache[224][ix["test"]],box_regressor))})
        crop_features[ix["test"]]=features(ix["test"],boxes=predicted_boxes)
    values=torch.cat([base[chosen],module.state_features(state)],1)
    raw=module.linear_predict(values,classifiers[chosen]).flatten()
    temperature,normal_threshold,error_threshold=calibrate(y[ix["val"]],raw[ix["val"]])
    probability=torch.sigmoid(2*raw/temperature)
    thresholds=(normal_threshold,error_threshold)
    old_thresholds=(old_metrics["normal_threshold"],old_metrics["error_threshold"])
    comparison={"selected_candidate":chosen,"exploratory_reused_test":True,"new_blind_test":False,
                "temperature":temperature,"normal_threshold":normal_threshold,"error_threshold":error_threshold,
                "metrics":{},"participant_intervals":{},"per_participant":{},"per_error_subtype":{},"per_state":{}}
    predictions=[]
    for split,indexes in ix.items():
        rows=[records[i] for i in indexes]
        yp=y[indexes].tolist(); new=probability[indexes].tolist(); old=[old_predictions[r["path"]]["scores"][1] for r in rows]
        new_m,decisions=metrics(yp,new,*thresholds)
        old_m,_=metrics(yp,old,*old_thresholds)
        comparison["metrics"][split]={"v1":old_m,"v2":new_m}
        if split != "train":
            comparison["participant_intervals"][split]={"v1":cluster_intervals(rows,old,old_thresholds),"v2":cluster_intervals(rows,new,thresholds)}
        comparison["per_participant"][split]={}
        for person in sorted({r["participant"] for r in rows}):
            p_ix=[j for j,r in enumerate(rows) if r["participant"]==person]
            comparison["per_participant"][split][person]={"v1":metrics([yp[j] for j in p_ix],[old[j] for j in p_ix],*old_thresholds)[0],"v2":metrics([yp[j] for j in p_ix],[new[j] for j in p_ix],*thresholds)[0]}
        for field,key in [("source_error_category","per_error_subtype"),("expected_state_id","per_state")]:
            comparison[key][split]={}
            for group in sorted({r[field] for r in rows}):
                p_ix=[j for j,r in enumerate(rows) if r[field]==group]
                comparison[key][split][str(group)]={"v1":metrics([yp[j] for j in p_ix],[old[j] for j in p_ix],*old_thresholds)[0],"v2":metrics([yp[j] for j in p_ix],[new[j] for j in p_ix],*thresholds)[0]}
        for j,i in enumerate(indexes.tolist()):
            predictions.append({**records[i],"v1_error_score":old[j],"v2_error_score":new[j],"v2_decision":decisions[j]})
    # State-only prior is a diagnostic baseline, not a selectable candidate.
    priors={s:float(y[tr][state[tr]==s].float().mean()) for s in (8,18)}
    diagnostic={"state_only_error_priors":priors,"state_only_metrics":{},
                "mean_assembly_area_fraction":{s:sum(v)/len(v) for s,v in area_by_split.items()},
                "candidate_parameter_count":candidates[chosen]["linear_parameters"],"v1_head_parameters":598*128+128+128*2+2,
                "subtype_counts":{s:dict(Counter(str(records[i]["source_error_category"]) for i in idx)) for s,idx in ix.items()},
                "normal_reference_train_excludes_same_participant":True}
    for split,indexes in ix.items():
        diagnostic["state_only_metrics"][split]=metrics(y[indexes].tolist(),[priors[records[i]["expected_state_id"]] for i in indexes])[0]
    # Box IoU is evaluated on development data only and never interpreted as error localization.
    def iou(a,b):
        lo=torch.maximum(a[:2],b[:2]); hi=torch.minimum(a[2:],b[2:]); inter=(hi-lo).clamp_min(0).prod()
        return float(inter/((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter).clamp_min(1e-9))
    diagnostic["predicted_assembly_box_mean_iou"]={s:sum(iou(predicted_boxes[i],torch.cat([box_targets[i,:2]-box_targets[i,2:]/2,box_targets[i,:2]+box_targets[i,2:]/2]).clamp(0,1)) for i in ix[s].tolist())/len(ix[s]) for s in ("train","val")}
    checkpoint=out / "assembly-error-v2.pt"
    torch.save({"encoder":network.state_dict(),"classifier":classifiers[chosen],"candidate_id":chosen,
                "box_regressor":box_regressor,"normal_bank":cache[224][normal_idx],"normal_bank_states":state[normal_idx],
                "temperature":temperature,"normal_threshold":normal_threshold,"error_threshold":error_threshold,
                "release_status":"research_only_not_for_approval","approval_eligible":False},checkpoint)
    comparison["elapsed_seconds"]=time.monotonic()-started
    comparison["approval_eligible"]=False
    dump(out / "comparison.json",comparison)
    dump(out / "predictions.json",predictions)
    dump(out / "diagnostics.json",diagnostic)
    limitations=["IndustReal STEMFIE 자동차 상태 8·18 연구이며 레고·종이접기 검사 모델이 아닙니다.",
        "기존 79장 시험셋을 재사용한 탐색 비교입니다. 새로운 독립 최종 평가를 확보하지 못했습니다.",
        "검증에 학습에 없던 부품 오류가 있고 참가자·상태·오류 종류 분포가 다릅니다.",
        "정상·오류 점수만 제공하며 오류 부품 위치·수정 동작·조립 승인 기능은 없습니다.",
        "소수 참가자의 부트스트랩 구간은 참고용이며 실사용 오승인율이나 안전성을 입증하지 않습니다."]
    dump(out / "manifest.json",{"id":"industreal-errors-v2","title":"IndustReal 오류 개선 연구 · 검증 선택 v2",
        "domain":"industreal_stemfie_car","model_version":"balanced-ridge-improvement-v2","data_version":"industreal-639-fixed-participant-v1",
        "license":"Dataset Apache-2.0; torchvision BSD-3-Clause code; ImageNet pretrained terms apply",
        "checkpoint":checkpoint.name,"checkpoint_sha256":sha(checkpoint),"expected_state_ids":["8","18"],
        "context_label":"기대 조립 상태","approval_eligible":False,"limitations":limitations,
        "selected_candidate":chosen,"test_status":protocol["test_status"]})
    print(json.dumps({"chosen":chosen,"metrics":comparison["metrics"],"diagnostics":diagnostic,"elapsed_seconds":comparison["elapsed_seconds"]},ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":main()
