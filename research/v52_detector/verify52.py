"""CPU verification of model locks, public data roles, runtime provenance, and saved learning."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os

ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parent

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def main():
    report={}
    lock=read(ROOT/"frozen.json")
    for name,value in lock["files"].items():
        assert sha(ROOT/name)==value,name
    alternative=ROOT/"uncapped"
    second=read(alternative/"frozen.json")
    assert second["original_freeze"]==sha(ROOT/"frozen.json") and not second["test_read"]
    for name,value in second["files"].items():
        assert sha(alternative/name)==value,name
    replay=read(alternative/"training.json")
    assert replay["A_replay_bitwise_equal"] and replay["model_B"]["steps"]==replay["model_A"]["steps"]
    for name,value in read(ROOT/"rank-data-lock.json")["files"].items():
        assert sha(ROOT/name)==value,name
    for name,value in read(ROOT/"aux-lock.json")["files"].items():
        assert sha(ROOT/name)==value,name
    assert all(r["role"]=="train" and r["domain"]=="training_only_manual_crop" for r in read(ROOT/"aux-rows.json"))
    for ver,folder in [("v50","target_v50_calibrated"),("v51","real_v51")]:
        assert lock["parent_"+ver]==sha(RESEARCH/folder/"frozen.json")
    rows=read(ROOT/"rank-scenes.json");queries=read(ROOT/"rank-rows.json")
    source=read(RESEARCH/"v52_photos/records.json")
    ext=[r for r in rows if r["domain"]=="real_multi_assembly"]
    role_sets=[{r["group"] for r in ext if r["split"]==s} for s in ["train","selection","calibration"]]
    assert not role_sets[0]&role_sets[1] and not role_sets[0]&role_sets[2] and not role_sets[1]&role_sets[2]
    source_images={r["image"]:r for r in source}
    for r in ext:
        assert sha(RESEARCH/r["image"])==r["sha256"]==source_images[r["image"]]["sha256"]
        assert r["objects"]==source_images[r["image"]]["targets"] and not r["exhaustive"]
    for ref in read(ROOT/"reference-sources.json").values():
        for item in ref["files"]:
            assert sha(RESEARCH/item["path"])==item["sha256"]
    assert any(q["role"]=="train" and q["domain"]=="real_multi_assembly" and q["present"] and q["source_type"]=="cad" for q in queries)
    assert all(q["best_after"]+1e-6>=q["best_before"] for q in queries)
    assert all(q["end"]-q["start"]<=q["base_count"]+32 for q in queries)
    for name in ("warmup-training.json","final-training.json"):
        record=read(ROOT/name)
        assert record["changed_tensors"] and record["steps"]>0
    assert read(ROOT/"rank-training.json")["changed"] and not lock["test_read"]
    report["train_public_multi_images"]=sum(r["split"]=="train" for r in ext)
    report["train_public_multi_requests"]=sum(r["role"]=="train" and r["domain"]=="real_multi_assembly" for r in queries)
    report["verified_direct_public_references"]=len(read(ROOT/"reference-sources.json"))
    report["checked_rank_requests"]=len(queries)
    report["locked_sources_weights_verified"]=True
    personal={os.environ.get(k,"").casefold() for k in ("USERNAME","USERPROFILE","COMPUTERNAME")}
    variants={v for v in personal if len(v)>1}
    variants.update(v.replace(chr(92),"/") for v in list(variants))
    variants.update(json.dumps(v,ensure_ascii=True)[1:-1] for v in list(variants))
    hits=[p.name for p in ROOT.rglob("*") if p.suffix in {".py",".json",".md",".log"} and any(v in p.read_text(encoding="utf-8").casefold() for v in variants)]
    assert not hits,hits
    report["host_identifier_matches"]=0
    report["uncapped_and_original_verified"]=True
    report["app_applied"]=False
    (ROOT/"verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))

if __name__=="__main__":
    main()

