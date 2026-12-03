"""Commit whole-image probabilities for the new, independently curated test before scoring."""
from collections import Counter
import torch

from network import HERE,R,LABELS,Extractor,digest,load_model,read,read_image,route,write_json
from data import signature

EXTERNAL = R/"category_v56_eval"
ARMS = ("v55","endpoints","v56")


def verify_lock():
    lock = read(HERE/"frozen.json")
    for n,checksum in lock["files"].items():
        assert digest(HERE/n)==checksum,n
    assert lock["parent_sha256"]==digest(R/"category_v55/frozen.json")
    old=read(R/"category_v55/frozen.json")
    for n in ("router.py","paired.pt"):
        assert digest(R/"category_v55"/n)==old["files"][n]
    assert old["parent_lock"]==digest(R/"category_v54/frozen.json")
    assert old["v54_router"]==digest(R/"category_v54/model.py")
    for n,checksum in lock["inputs"].items():
        assert digest(R/n/"manifest.json")==checksum,n


class Inference:
    def __init__(self,device="cuda"):
        self.extractor=Extractor(device)
        self.models={arm:load_model(arm,device) for arm in ARMS if arm!="v55"}

    @torch.inference_mode()
    def predict(self,images):
        early,middle,valid,prior = self.extractor.batch(images)
        probs = {arm:model(early,middle,valid,prior)[0].exp() for arm,model in self.models.items()}
        return {"v55":prior,**probs}


def seal_predictions(inputs,external_lock):
    values = read(R/"category_v55/manifest.json")["rows"]
    near = {int(r["phash"],16) for r in values}
    pixels = {r["pixels"] for r in values}
    for r in read(HERE/"extra-rows.json")["rows"]:
        px,ph=signature(read_image(R/r["path"]))
        near.add(ph)
        pixels.add(px)
    engine=Inference()
    rows,excluded=[],{}
    for start in range(0,len(inputs),6):
        batch=inputs[start:start+6]
        images=[]
        for r in batch:
            path=(EXTERNAL/r["image"]).resolve()
            assert path.is_relative_to(EXTERNAL) and digest(path)==r["sha256"]
            im=read_image(path)
            px,ph=signature(im)
            if px in pixels or min((v^ph).bit_count() for v in near)<=3:
                excluded[r["id"]]="duplicate/near-duplicate before scoring"
            pixels.add(px)
            near.add(ph)
            images.append(im)
        probs=engine.predict(images)
        for i,r in enumerate(batch):
            rows.append(dict(id=r["id"],arms={a:dict(p=p[i].tolist(),decision=int(route(p[i:i+1])[0]),
                             top=int(p[i].argmax())) for a,p in probs.items()}))
    write_json(HERE/"predictions.json",dict(model_lock=digest(HERE/"frozen.json"),external_lock=external_lock,
               excluded=excluded,rows=rows))


def small(label):
    return (label["label"]=="lego" and label.get("clutter") is True and label.get("single_target") is True
            and 0<label.get("area_fraction",1)<=.10)


def aggregate(rows,answers):
    masks=dict(all=lambda r:True,lego=lambda r:r["label"]=="lego",small=small,
        origami=lambda r:r["label"]=="origami",stapler=lambda r:r["kind"]=="stapler",
        sharpener=lambda r:r["kind"]=="sharpener",non_lego=lambda r:r["label"]!="lego")
    scores={}
    for name,fn in masks.items():
        subset=[r for r in rows if fn(answers[r["id"]])]
        scores[name]={}
        for arm in ARMS:
            c=Counter(n=len(subset),correct=0,wrong=0,held=0,as_lego=0,top_correct=0,top_lego=0,
                      gained_lego_vs_v55=0,lost_lego_vs_v55=0)
            for r in subset:
                truth=LABELS.index(answers[r["id"]]["label"])
                d=r["arms"][arm]["decision"]
                first=r["arms"][arm]["top"]
                c["correct" if d==truth else ("held" if d==3 else "wrong")]+=1
                c["as_lego"]+=int(d==1)
                c["top_lego"]+=int(first==1)
                c["top_correct"]+=int(first==truth)
                old=r["arms"]["v55"]["decision"]
                c["gained_lego_vs_v55"]+=int(d==1 and old!=1)
                c["lost_lego_vs_v55"]+=int(d!=1 and old==1)
            scores[name][arm]=dict(c)
    return scores


def main():
    verify_lock()
    frozen=read(EXTERNAL/"frozen.json")
    ext_sha=digest(EXTERNAL/"frozen.json")
    assert frozen["files"]["inputs.json"]==digest(EXTERNAL/"inputs.json")
    inputs=read(EXTERNAL/"inputs.json")
    if not (HERE/"predictions.json").exists():
        seal_predictions(inputs,ext_sha)
    pred=read(HERE/"predictions.json")
    assert pred["external_lock"]==ext_sha and pred["model_lock"]==digest(HERE/"frozen.json")
    assert [r["id"] for r in inputs]==[r["id"] for r in pred["rows"]]
    assert frozen["files"]["labels.json"]==digest(EXTERNAL/"labels.json")
    answers={r["id"]:r for r in read(EXTERNAL/"labels.json")}
    assert len(inputs)==len(answers) and all(r["id"] in answers for r in inputs)
    metrics=aggregate([r for r in pred["rows"] if r["id"] not in pred["excluded"]],answers)
    write_json(HERE/"evaluation.json",dict(metrics=metrics,excluded=pred["excluded"],pred_hash=digest(HERE/"predictions.json")))
    print({k:{a:m["as_lego"] for a,m in arms.items()} for k,arms in metrics.items()})


if __name__=="__main__":
    main()
