"""CPU-only audit of experiment lineage, splits, error budget, and frozen weights."""
from pathlib import Path
import json
import hashlib
import os
from collections import Counter

ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    data_lock=read(ROOT/"data-lock.json")
    model_lock=read(ROOT/"frozen.json")
    train=read(ROOT/"training-plan.json")
    prep=read(ROOT/"source-plan.json")
    rows=read(ROOT/"rows.json")
    old=read(RESEARCH/"target_v50/protocol.json")
    source=read(RESEARCH/"alignment_v24/source/real-records.json")
    checks={}
    for category, files in [("data",data_lock["files"]),("model",model_lock["files"]),
                            ("train",train["sources"]),("extra",train["extra"])]:
        for name, expected in files.items():
            checks[category+"/"+name] = sha(ROOT/name)==expected
    checks["v50_parent"]=sha(RESEARCH/"target_v50_calibrated/frozen.json")==model_lock["v50_parent_freeze"]==train["v50_freeze_sha256"]
    checks["v49_parent"]=sha(RESEARCH/"proposals_v49_native/frozen.json")==train["v49_freeze_sha256"]
    checks["test_selection"]=sha(RESEARCH/"real_v51_eval/selection-frozen.json")==model_lock["evaluation_selection_sha256"]==train["evaluation_selection_sha256"]
    checks["source_rows"]=sha(RESEARCH/"alignment_v24/source/real-records.json")==prep["source_rows_sha256"]
    checks["source_roles"]=prep["roles"]==old["roles"] and all(
        r["role"]==old["roles"][source[r["index"]]["sequence"]]==old["roles"][r["target"]]
        for r in rows)
    checks["source_photo_counts"]=Counter((role:=prep["roles"][key]) for key,ids in prep["source_indices"].items() for i in ids)==dict(train=400,selection=80,calibration=80)
    checks["new_frames_exclude_v50_selected_photos"]=not ({r["index"] for r in rows}&set(old["selected_source_indices"]))
    checks["paired_requests"]=all((r["source"]==r["target"])==r["present"] for r in rows)
    extra=read(ROOT/"extra-usage.json")
    checks["verified_extra"]=extra["verified_photos"]==13 and extra["requests"]==39 and extra["assembly_absence_only"]
    external=RESEARCH/"real_v51_data"
    a,b=(read(external/name) for name in ["train-loose.json","holdout-loose.json"])
    checks["disjoint_new_real_capture_dates"]=not({r["capture_day"] for r in a}&{r["capture_day"] for r in b})
    checks["new_real_manifests"]=sha(external/"holdout-loose.json")==train["external_absent_holdout_manifest_sha256"] and sha(external/"split-lock.json")==train["external_absent_split_sha256"]
    checks["holdout_never_in_training"]=not({r["path"] for r in b}&{r["source"] for r in read(ROOT/"extra-rows.json")})
    dev=read(ROOT/"development.json")
    budget=model_lock["policy"]["calibration_wrong_budget"]
    checks["fixed_budget_applied"]=dev["calibration"]["v50"]["wrong"]==budget and all(dev["calibration"][m]["wrong"]<=budget for m in ["v51","v50_control"])
    checks["real_training"]=dev["training"]["optimizer_steps"]>0 and len(dev["training"]["changed_parameter_tensors"])>=4
    patterns={os.environ.get(name,"").casefold() for name in ["USERPROFILE","USERNAME","COMPUTERNAME"]}
    patterns={p for p in patterns if len(p)>1}
    patterns.update(json.dumps(p,ensure_ascii=True)[1:-1] for p in tuple(patterns))
    hits=[]
    for p in ROOT.iterdir():
        if p.suffix in {".json",".md",".py",".txt"}:
            text=p.read_text(encoding="utf-8").casefold()
            if any(s in text or s.replace("\\","/") in text for s in patterns):
                hits.append(p.name)
    checks["private_identifier_strings"]=not hits
    result=dict(checks=checks,failed=[k for k,v in checks.items() if not v],personal_identifier_files=hits)
    (ROOT/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    assert not result["failed"],result["failed"]
    print("v51 verifier passed",len(checks),"checks; personal identifiers",len(hits))


if __name__=="__main__":
    main()
