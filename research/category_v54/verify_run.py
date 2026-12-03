"""Verify saved split, weights, external prediction lock, metrics and offline inference."""
import json
import torch
from model import HERE,R,LABELS,digest,read,load_arm,read_image,resize,tensor,route,measures


def main():
    freeze=read(HERE/"frozen.json")
    for name,sha in freeze["files"].items():
        assert digest(HERE/name)==sha
    manifest=read(HERE/"manifest.json")
    groups={role:{r["group"] for r in manifest["rows"] if r["split"]==role} for role in ("train","dev")}
    assert groups["train"].isdisjoint(groups["dev"])
    assert not any(r["path"].startswith("category_v54_external/") for r in manifest["rows"])
    report=read(HERE/"external-evaluation.json")
    pred=read(HERE/"external-predictions.json")
    assert report["predictions_sha256"]==digest(HERE/"external-predictions.json")
    assert pred["model_lock"]==digest(HERE/"frozen.json")
    ext=R/"category_v54_external"
    assert pred["external_lock"]==digest(ext/"frozen.json")
    gt={row["id"]:LABELS.index(row["label"]) for row in read(ext/"labels.json")}
    truth=[gt[k] for k in pred["ids"]]
    for arm,p in pred["arms"].items():
        expected=measures(truth,p["top"],p["decisions"])
        assert all(report["metrics"][arm][k]==v for k,v in expected.items())
    row=next(r for r in manifest["rows"] if r["split"]=="dev")
    net=load_arm("tuned","cpu")
    with torch.no_grad():
        probs=net(tensor(resize(read_image(R/row["path"],row["crop"])))[None]).softmax(1)
    assert probs.shape==(1,3) and bool(torch.isfinite(probs).all()) and 0<=int(route(probs))<=3
    print(json.dumps(dict(train_groups=len(groups["train"]),dev_groups=len(groups["dev"]),
                          external_photos=len(gt),saved_metrics_verified=True,local_cpu_inference=True)))


if __name__=="__main__":
    main()
