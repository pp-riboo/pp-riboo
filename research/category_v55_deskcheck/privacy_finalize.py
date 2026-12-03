"""Apply a full-resolution privacy-only review without reading any predictions."""
from pathlib import Path
from collections import Counter
import shutil
from PIL import Image
from acquire import HERE, R, base

FIRST_SHA="c60842ccfdb6b141d6dc0a55423856fefa30ab5b4840426dc163c948698f3d62"
REMOVE={"desk-1033":"visible product label with machine-readable code",
        "desk-1071":"printed manufacturing barcode and label in background",
        "desk-1044":"lettering on a souvenir, potentially a personal name"}


def main():
    target=HERE/"frozen.json"
    first=base.sha(target.read_bytes())
    if first!=FIRST_SHA:
        assert base.read(target)["previous_lock"]==FIRST_SHA
        return
    before=HERE/"initial-audit"
    before.mkdir(exist_ok=True)
    for name in ("frozen.json","inputs.json","labels.json","qualification.json"):
        shutil.copyfile(HERE/name,before/name)
    old_inputs=base.read(HERE/"inputs.json");old_labels=base.read(HERE/"labels.json")
    assert {v["id"] for v in old_inputs}=={v["id"] for v in old_labels}
    assert set(REMOVE)<={v["id"] for v in old_inputs}
    inputs=[r for r in old_inputs if r["id"] not in REMOVE]
    labels=[r for r in old_labels if r["id"] not in REMOVE]
    base.write(HERE/"inputs.json",inputs);base.write(HERE/"labels.json",labels)
    review=dict(reviewed_all_retained_at_800px=[r["id"] for r in old_inputs],removed=REMOVE,
                source_selection_saw_model_predictions=False,initial_lock=first,replacements=0)
    base.write(HERE/"privacy-review.json",review)
    q=base.read(HERE/"qualification.json")
    q.update(initial_qualified=len(old_inputs),kept=len(inputs),full_resolution_privacy_removed=REMOVE,
             surviving_member_ids=sorted(r["id"].split("-")[-1] for r in inputs))
    base.write(HERE/"qualification.json",q)
    for r in old_inputs:
        if r["id"] in REMOVE:
            p=(HERE/r["image"]).resolve()
            assert p.is_relative_to((HERE/"photos").resolve()) and p.stem==r["id"].split("-")[-1]
            p.unlink()
    for p in (HERE/"staging").glob("review-[0-9][0-9].jpg"):
        p.unlink()
    base.sheets([base.read(HERE/"staging"/(r["id"].split("-")[-1]+".json")) for r in inputs])
    old=base.read(before/"frozen.json")
    names=list(old["files"])+["privacy-review.json","privacy_finalize.py"]
    for r in inputs:
        p=HERE/r["image"]
        assert base.sha(p.read_bytes())==r["sha256"]
        with Image.open(p) as im: assert not im.info and not im.getexif()
    assert len(inputs)==len(list((HERE/"photos").glob("*.png")))==len(labels)
    base.write(target,dict(previous_lock=first,model_lock=old["model_lock"],
               files={n:base.sha((HERE/n).read_bytes()) for n in names},retained=len(inputs),
               selection_reviewer_saw_predictions=False))
    print(len(inputs),sum(r["single_target"] for r in labels),Counter(r["source_group"] for r in labels),
          base.sha(target.read_bytes()))


if __name__=="__main__":
    main()
