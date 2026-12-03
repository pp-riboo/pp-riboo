"""Verify frozen data, scores, paired labels, intervention results and offline inference."""
from collections import Counter
import torch
from score import ARMS,EXTERNAL,Inference,aggregate,small,verify_lock
from intervention import change
from network import HERE,R,LABELS,digest,read,read_image


def main():
    verify_lock()
    external=read(EXTERNAL/"frozen.json")
    for name in ("inputs.json","labels.json"):
        assert external["files"][name]==digest(EXTERNAL/name)
    for r in read(EXTERNAL/"inputs.json"):
        assert digest(EXTERNAL/r["image"])==r["sha256"]
    pred=read(HERE/"predictions.json")
    report=read(HERE/"evaluation.json")
    assert report["pred_hash"]==digest(HERE/"predictions.json")
    assert pred["model_lock"]==digest(HERE/"frozen.json") and pred["external_lock"]==digest(EXTERNAL/"frozen.json")
    answers={r["id"]:r for r in read(EXTERNAL/"labels.json")}
    allowed=[r for r in pred["rows"] if r["id"] not in pred["excluded"]]
    assert aggregate(allowed,answers)==report["metrics"]
    pairs=read(R/"category_v56_pairs/manifest.json")["rows"]
    owners,paths={},{}
    for p in pairs:
        assert owners.setdefault(p["group"],p["split"])==p["split"]
        for k in ("positive","negative"):
            assert paths.setdefault(p[k],p["split"])==p["split"] and (R/p[k]).is_file()
            assert digest(R/p[k])==p[k+"_sha256"]
    used=read(HERE/"extra-rows.json")
    assert all(digest(R/r["path"])==r["sha256"] for r in used["rows"])
    loaded={r["path"] for r in used["rows"]}
    assert not loaded.intersection(p for p,s in paths.items() if s=="holdout")
    assert all(p in loaded for p,s in paths.items() if s!="holdout")
    verified=read(HERE/"interventions.json")
    assert verified["prediction_sha"]==report["pred_hash"]
    mask=verified["masking"]
    assert {r["id"] for r in mask["rows"]}=={r["id"] for r in allowed if small(answers[r["id"]])}
    assert change(mask["rows"],("original","target"))==mask["target"]
    assert change(mask["rows"],("original","nearby"))==mask["nearby"]
    held=verified["real"]["rows"]
    assert {r["id"] for r in held}=={p["id"] for p in pairs if p["split"]=="holdout"}
    assert change([r for r in held if r["scope"]=="whole"],("present","cleared"))==verified["real"]["whole"]
    torch.set_num_threads(3)
    image=read_image(R/next(r["path"] for r in used["rows"] if r["split"]=="dev"))
    with torch.inference_mode():
        predictions=Inference("cpu").predict([image])
        for name in ARMS:
            q=predictions[name]
            assert q.shape==(1,len(LABELS)) and q.isfinite().all() and abs(q.sum().item()-1)<1e-5
    print("Frozen weights and photo scores verified.",len(allowed),"external images.",Counter(p["split"] for p in pairs),
          "matched events. Offline CPU inference passed.")


if __name__=="__main__":
    main()
