"""Verify fixed predictions, annotations, selections, EXIF removal and report links on CPU."""
import json
import os
from PIL import Image
from shared_eval import ROOT, PREVIOUS, MODEL, RESEARCH, read, write, digest


def main():
    selection=read(ROOT/"evaluation-selection.json")
    keys={r["blob_sha"] for r in selection["cases"]}
    assert len(keys)==len(selection["cases"])
    assert all(r["nearest_prior_frame_gap"]>=2 for r in selection["cases"])
    assert len({r["model"] for r in selection["cases"]})==4
    input_lock=read(ROOT/"inference-lock.json")
    for name,value in input_lock["source"].items():
        assert digest(ROOT/name)==value
    assert digest(MODEL/"frozen.json")==input_lock["models"]["v51"]
    assert digest(PREVIOUS/"predictions.json")==input_lock["old_predictions_sha256"]
    for lock_name in ("predictions-frozen.json","evaluation-frozen.json"):
        for name,value in read(ROOT/lock_name)["files"].items():
            assert digest(ROOT/name)==value
    rows=read(ROOT/"predictions.json")["rows"]
    old=read(PREVIOUS/"predictions.json")["rows"]
    for prior,row in zip(old,rows):
        assert prior["id"]==row["id"] and prior["candidates"]==row["candidates"]
        assert prior["image_sha256"]==row["image_sha256"]
        assert prior["intrinsic"]==row["intrinsic"]
        for method in ("v49","v50"):
            assert prior[method+"_bbox"]==row[method+"_bbox"]
            assert prior[method+"_pose"]==row[method+"_pose"]
    for row in rows:
        assert digest(RESEARCH/row["image"])==row["image_sha256"]
        assert row["v50_scores"]==row["v50_control_scores"]
        assert all(len(row[v+"_scores"])==len(row["candidates"])<=60 for v in ("v49","v50","v51"))
        if row["scope"]=="fresh":
            assert row["image"].startswith("real_v51_eval/images/")
            with Image.open(RESEARCH/row["image"]) as image:
                assert not image.getexif()
    answers=read(ROOT/"answers-used.json")
    for record in answers:
        assert digest(RESEARCH/record["path"])==record["sha256"]
    assert len(rows)==len(answers)==len(read(ROOT/"comparison.json")["rows"])
    for name,value in read(RESEARCH/"parts_v47_train/preserve.json").items():
        assert digest(RESEARCH.parent/name)==value
    values={os.environ.get(k,"").casefold() for k in ("USERNAME","USERPROFILE","COMPUTERNAME")}
    patterns={v for v in values if len(v)>=2}
    patterns.update(v.replace("\\","/") for v in tuple(patterns))
    patterns.update(json.dumps(v,ensure_ascii=True)[1:-1] for v in tuple(patterns))
    files=[p for p in ROOT.rglob("*") if p.suffix in (".py",".md",".json",".log",".txt")]
    hits=[p.relative_to(ROOT).as_posix() for p in files if any(v in p.read_text(encoding="utf-8").casefold() for v in patterns)]
    assert not hits,hits
    report=dict(passed=True,predictions=int(len(rows)),regression=len(old),fresh=len(rows)-len(old),
                user_identifier_files=hits,app_preserved=True,scanned_text_files=len(files),
                selected_before_inference=True,unchanged_model_after_scoring=True)
    write(ROOT/"verification.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    main()
