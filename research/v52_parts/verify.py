"""Verify local CPU artifact provenance and the separation of the three identity splits."""
from pathlib import Path
import hashlib
import json
import os
from PIL import Image

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lock=read(ROOT/"frozen.json")
    for name,expected in lock["files"].items():
        assert sha(ROOT/name)==expected
    plan=read(ROOT/"plan.json")
    subsets=[set(plan[name]) for name in ["train_families","selection_families","calibration_families"]]
    old=read(ROOT.parent/"parts_v47/manifest.json")
    subsets.append({r["canonical_family"] for r in old if r["split"]=="test"})
    assert len(set.union(*subsets))==sum(map(len,subsets))
    assert not (subsets[0] & set(plan["excluded_existing_probe_families"]))
    assert sha(ROOT.parent/"parts_v47_train/model.pt")==plan["parent_checkpoint"]
    for k,v in plan["source_manifests"].items():
        path=ROOT.parent/"parts_v47/manifest.json" if k=="v47" else ROOT/("additional-"+k.split("_")[1]+".json")
        assert sha(path)==v
    seen={r["pixel_sha256"] for r in old}
    blocks={r["source_group"] for r in old}
    extra=[]
    for role in ["train","dev","test"]:
        for row in read(ROOT/("additional-"+role+".json")):
            assert row["split"]==role and row["source_group"] not in blocks and row["pixel_sha256"] not in seen
            blocks.add(row["source_group"])
            seen.add(row["pixel_sha256"])
            extra.append(row)
    result=read(ROOT/"comparison.json")
    assert result["model"]==sha(ROOT/"frozen.json") and result["results_sha256"]==sha(ROOT/"predictions.json")
    comparison=result["matched_legacy_probe"]
    assert set(comparison)=={"v50","v51","v52"} and all(r["photos"]==11 and r["absent_requests"]==33 for r in comparison.values())
    cross=read(ROOT/"cross-data.json")
    assert cross["plan"]==sha(ROOT/"cross-plan.json")
    assert read(ROOT/"cross-plan.json")["frozen"]==sha(ROOT/"frozen.json")
    assert read(ROOT/"cross-results.json")["predictions_sha256"]==sha(ROOT/"cross-predictions.json")
    records=extra+cross["refs"]+cross["items"]
    for r in records:
        p=(ROOT/r["path"]).resolve()
        assert p.is_relative_to(ROOT) and sha(p)==r["sha256"]
        with Image.open(p) as im:
            assert not im.getexif()
    ids={os.environ.get(k,"").casefold() for k in ("USERNAME","USERPROFILE","COMPUTERNAME")}
    patterns={v for v in ids if len(v)>1}
    patterns|={v.replace(chr(92),"/") for v in patterns}
    patterns|={json.dumps(v,ensure_ascii=True)[1:-1] for v in patterns}
    files=[p for p in ROOT.glob("*") if p.suffix in {".md",".py",".json",".txt",".log"}]
    for p in files:
        contents=p.read_text(encoding="utf8").casefold()
        assert not any(v in contents for v in patterns)
    output=dict(passed=True,split_family_sizes=[len(s) for s in subsets],new_local_pngs_verified=len(records),
                additional_real_photos=len(extra),external_crops=len(cross["items"]),text_files_scanned=len(files),
                user_identifiers=0,app_applied=False)
    (ROOT/"verification.json").write_text(json.dumps(output,indent=2),encoding="utf8")
    print(json.dumps(output))


if __name__=="__main__":
    main()
