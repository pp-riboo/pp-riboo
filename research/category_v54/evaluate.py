"""Freeze all predictions from the same photographs before opening external labels."""
import hashlib
import json
import os
os.environ.update(HF_HUB_OFFLINE="1",WANDB_MODE="disabled",DO_NOT_TRACK="1")
import torch
from model import (HERE,R,LABELS,Router,WEIGHTS,digest,read,read_image,resize,tensor,
                   route,measures,load_arm,legacy_bank,legacy_predict)


@torch.no_grad()
def main():
    predfile=HERE/"external-predictions.json"
    reportfile=HERE/"external-evaluation.json"
    if reportfile.exists():
        raise FileExistsError("External set already scored")
    ext=R/"category_v54_external"
    policy=read(HERE/"protocol.json")
    assert digest(ext/"frozen.json")==policy["external_lock_sha256"]
    external=read(ext/"frozen.json")
    lock=read(HERE/"frozen.json")
    for name,checksum in lock["files"].items():
        assert digest(HERE/name)==checksum
    assert digest(WEIGHTS)==lock["imagenet_weights"]
    assert digest(R.parent/"unity/Assets/Yaneodo/Resources/catalog39.json")==lock["legacy_catalog"]
    assert digest(R/"guide_v40/records.json")==lock["legacy_train_render_manifest"]
    assert digest(ext/"inputs.json")==external["files"]["inputs.json"]
    head=load_arm("linear","cuda")
    net=load_arm("tuned","cuda")
    frozen=Router(pretrained=True).cuda().eval()
    if not predfile.exists():
        records=read(ext/"inputs.json")
        img=[]
        for row in records:
            path=(ext/row["image"]).resolve()
            assert path.is_relative_to(ext) and digest(path)==row["sha256"]
            img.append(read_image(path))
        # Include identical preprocessed-image screening against train/development
        # before any scoring. The dataset curator separately locked public source identity.
        def pixels(im):
            return hashlib.sha256(im.resize((48,48)).tobytes()).digest()
        external_pixels={pixels(im) for im in img}
        assert len(external_pixels)==len(img)
        for row in read(HERE/"manifest.json")["rows"]:
            assert pixels(read_image(R/row["path"],row["crop"])) not in external_pixels
        bank=legacy_bank(frozen)
        arms={name:{"top":[],"decisions":[]} for name in ("legacy_visual","linear","tuned")}
        for start in range(0,len(img),32):
            batch=img[start:start+32]
            lt,lg=legacy_predict(batch,frozen,bank)
            arms["legacy_visual"]["top"].extend(lt.tolist())
            arms["legacy_visual"]["decisions"].extend(lg.tolist())
            inputs=torch.stack([tensor(resize(im)) for im in batch]).cuda()
            for name,m in (("linear",head),("tuned",net)):
                p=m(inputs).softmax(1)
                arms[name]["top"].extend(p.argmax(1).tolist())
                arms[name]["decisions"].extend(route(p).tolist())
        predfile.write_text(json.dumps(dict(model_lock=digest(HERE/"frozen.json"),
            external_lock=policy["external_lock_sha256"],ids=[r["id"] for r in records],arms=arms),
            indent=2),encoding="utf-8")
    pred=read(predfile)
    assert pred["model_lock"]==digest(HERE/"frozen.json") and pred["external_lock"]==policy["external_lock_sha256"]
    assert digest(ext/"labels.json")==external["files"]["labels.json"]
    answers={r["id"]:LABELS.index(r["label"]) for r in read(ext/"labels.json")}
    assert set(answers)==set(pred["ids"]) and len(pred["ids"])==len(answers)
    truth=[answers[key] for key in pred["ids"]]
    metrics={name:measures(truth,arm["top"],arm["decisions"]) for name,arm in pred["arms"].items()}
    for name,arm in pred["arms"].items():
        metrics[name]["other_routed_as_lego_or_origami"]=sum(t==2 and g in (0,1) for t,g in zip(truth,arm["decisions"]))
        metrics[name]["target_routed_to_correct_guide_category"]=sum(t<2 and t==g for t,g in zip(truth,arm["decisions"]))
    reportfile.write_text(json.dumps(dict(predictions_sha256=digest(predfile),metrics=metrics,
        selection_on_external=False,app_applied=False,task="category only; other and hold are distinct"),
        indent=2),encoding="utf-8")
    print("external",[(n,v["top_correct"],v["accepted_correct"],v["accepted_wrong"],v["held"]) for n,v in metrics.items()])


if __name__=="__main__":
    main()
