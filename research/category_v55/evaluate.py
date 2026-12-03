"""Run blind, whole-photo inference and commit every prediction before opening labels."""
import argparse
import math
import torch

from router import (HERE,R,LABELS,Encoders,digest,load_head,measures,predict_probs,read,
                    read_image,route,write_json)
from data import signature

EXT = R/"category_v55_eval"


def check_lock():
    lock = read(HERE/"frozen.json")
    for name,sha in lock["files"].items():
        assert digest(HERE/name)==sha,name
    assert digest(R/"category_v54/frozen.json")==lock["parent_lock"]
    assert digest(R/"category_v54/model.py")==lock["v54_router"]
    for folder,sha in lock["upstream_manifests"].items():
        assert digest(R/folder/"manifest.json")==sha,folder
    return lock


def paired_counts(old, new, mask, matches):
    before = [matches(i,p) for i,p in enumerate(old) if mask[i]]
    after = [matches(i,p) for i,p in enumerate(new) if mask[i]]
    gains = sum(b and not a for a,b in zip(before,after))
    losses = sum(a and not b for a,b in zip(before,after))
    discordant = gains+losses
    exact = min(1.,2*sum(math.comb(discordant,j) for j in range(min(gains,losses)+1))/2**discordant)
    return dict(n=len(before),before=sum(before),after=sum(after),gained=gains,lost=losses,
                paired_exact_p=round(exact,6))


@torch.inference_mode()
def predict(records, external_lock, ext, output):
    encoder = Encoders("cuda")
    head = load_head("cuda")
    whole = load_head("cuda","whole")
    training = read(HERE/"manifest.json")["rows"]
    prior = read(R/"category_v54/manifest.json")["rows"]
    train_pixels = {r["pixels"] for r in training}
    train_hashes = {int(r["phash"],16) for r in training}
    # The parent used both full views and object crops. Include the old external
    # frames only for duplicate screening; their labels and predictions are unused.
    previous_ext = R/"category_v54_external"
    prior_views = [(R/r["path"],r["crop"]) for r in prior]
    prior_views.extend((previous_ext/r["image"],None) for r in read(previous_ext/"inputs.json"))
    for path,box in prior_views:
        pixel,phash = signature(read_image(path,box))
        train_pixels.add(pixel)
        train_hashes.add(phash)
    predictions = []
    near = []
    seen, hashes = set(),set()
    for start in range(0,len(records),6):
        batch = records[start:start+6]
        images = []
        for row in batch:
            path = (ext/row["image"]).resolve()
            assert path.is_relative_to(ext) and digest(path)==row["sha256"],row["id"]
            im = read_image(path)
            pixel,phash = signature(im)
            distance = min((v^phash).bit_count() for v in train_hashes.union(hashes))
            if pixel in train_pixels or pixel in seen:
                distance = 0
            if distance <= 3:
                near.append({"id":row["id"],"min_hamming":distance})
            seen.add(pixel)
            hashes.add(phash)
            images.append(im)
        features,_,linear,tuned = encoder.batch(images)
        arms = dict(v54_tuned=tuned.softmax(1),v54_linear=linear.softmax(1),v55_whole=predict_probs(whole,features,linear,tuned),
                    v55=predict_probs(head,features,linear,tuned))
        for i,row in enumerate(batch):
            outputs = {name:dict(prob=p[i].tolist(),top=int(p[i].argmax()),decision=int(route(p[i:i+1])[0]))
                       for name,p in arms.items()}
            predictions.append(dict(id=row["id"],arms=outputs))
    write_json(output,dict(model_lock=digest(HERE/"frozen.json"),
        external_lock=external_lock,rows=predictions,near_training=near))


def aggregate(rows, answers):
    ids = [r["id"] for r in rows]
    truth = [LABELS.index(answers[k]["label"]) for k in ids]
    scores, comparisons = {},{}
    for name in rows[0]["arms"]:
        top = [r["arms"][name]["top"] for r in rows]
        decisions = [r["arms"][name]["decision"] for r in rows]
        scores[name] = measures(truth,top,decisions)
    current = [r["arms"]["v55"]["decision"] for r in rows]
    for arm in ("v54_tuned","v54_linear","v55_whole"):
        old = [r["arms"][arm]["decision"] for r in rows]
        items = {}
        for label_id, label in enumerate(LABELS):
            mask = [t==label_id for t in truth]
            for key,fun in [("correct",lambda i,p:p==truth[i]),("wrong",lambda i,p:p!=3 and p!=truth[i]),
                            ("as_lego",lambda i,p:p==1)]:
                items[label+"_"+key] = paired_counts(old,current,mask,fun)
        for max_area in (.10,.20):
            mask = []
            for k in ids:
                entry = answers[k]
                area = entry.get("area_fraction")
                if area is None and entry.get("bbox"):
                    x,y,x1,y1 = entry["bbox"]
                    area = (x1-x)*(y1-y)
                mask.append(entry["label"]=="lego" and entry.get("clutter") is True
                            and entry.get("single_target") is True and area is not None and 0 < area <= max_area)
            items[f"clutter_area_at_most_{max_area:.2f}"] = paired_counts(old,current,mask,lambda i,p:p==1)
        comparisons[arm] = items
    return dict(metrics=scores, paired=comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-check",action="store_true")
    args = parser.parse_args()
    ext = R/"category_v55_scenecheck" if args.scene_check else EXT
    prefix = "scene-" if args.scene_check else ""
    pred_file = HERE/(prefix+"predictions.json")
    check_lock()
    locked = digest(ext/"frozen.json")
    external = read(ext/"frozen.json")
    assert digest(ext/"inputs.json")==external["files"]["inputs.json"]
    records = read(ext/"inputs.json")
    if not pred_file.exists():
        predict(records,locked,ext,pred_file)
    predicted = read(pred_file)
    assert predicted["model_lock"]==digest(HERE/"frozen.json") and predicted["external_lock"]==locked
    assert digest(ext/"labels.json")==external["files"]["labels.json"]
    answers = {r["id"]:r for r in read(ext/"labels.json")}
    ids = [r["id"] for r in predicted["rows"]]
    assert len(set(ids))==len(ids)==len(answers) and set(answers)==set(ids)
    # Pre-score exclusion rule for near-duplicate prior images. Keep all-image
    # counts for audit and report each excluded id; the rule does not use labels.
    exclude = {r["id"] for r in predicted["near_training"]}
    rows = [r for r in predicted["rows"] if r["id"] not in exclude]
    report = aggregate(rows,answers)
    write_json(HERE/(prefix+"evaluation.json"),dict(predictions_sha256=digest(pred_file),
        external_lock=locked,excluded_near_duplicates=sorted(exclude),app_applied=False,**report))
    print({k:(v["top_correct"],v["accepted_correct"],v["accepted_wrong"],v["held"]) for k,v in report["metrics"].items()})


if __name__ == "__main__":
    main()
