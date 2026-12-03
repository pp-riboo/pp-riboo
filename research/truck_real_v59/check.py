"""Verify local privacy, data separation and the measured 31146 outcomes."""
from collections import Counter
import json
from pathlib import Path

from PIL import Image
from wedge import brightness, cut, picture
from vision import HERE, PRIVATE, case, digest, read, write


def main():
    rows=read(PRIVATE/"manifest.json")
    by_id={r["id"]:r for r in rows}
    assert len(by_id)==50 and len({r["sha256"] for r in rows})==50
    for row in rows:
        path=PRIVATE/row["file"]
        assert path.resolve().is_relative_to(PRIVATE.resolve()) and digest(path)==row["sha256"]
        with Image.open(path) as image:
            assert not image.getexif() and not image.info
    roles=("train","dev","test")
    steps={role:{r["step"] for r in rows if r["split"]==role} for role in roles}
    assert sum(map(len,steps.values()))==len(set.union(*steps.values()))
    result=read(PRIVATE/"results.json")
    assert result["weights"]==digest(PRIVATE/"model.pt")
    for role in ("dev","test"):
        for model in result[role].values():
            for r in model["detail"]:
                q=by_id[r["id"]]
                assert q["step"] in steps[role]
                assert any(case(b)==case(q) and b["view"]<q["view"] for b in rows)
    wedge=read(PRIVATE/"wedge-results.json")
    lock=read(PRIVATE/"wedge-freeze.json")
    assert wedge["weights"]==lock["weights"]==digest(PRIVATE/"wedge.pt")
    threshold=lock["brightness_threshold"]
    # Additional diagnostic: reuse the original training threshold on the
    # already frozen automatic boxes, without fitting to the four test labels.
    color=[]
    for r in wedge["rows"]:
        b=r["automatic"]["box"]
        value=brightness(cut(picture(by_id[r["id"]]),b))
        color.append(dict(id=r["id"],review=r["review_visible"],visible=value>=threshold,
                          correct=r["review_visible"]==(value>=threshold)))
    stats=dict(split={r:dict(photos=sum(row["split"]==r for row in rows),
                              steps=len(steps[r]),cases=len({case(row) for row in rows if row["split"]==r})) for r in roles},
               metadata_free_images=len(rows),all_photo_hashes_unique=True,
               same_physical_assembly=True,step11_auto_brightness=color)
    write(PRIVATE/"verified.json",stats)
    print("verified",stats["split"],"automatic-site color rule",sum(r["correct"] for r in color),"/",len(color))


if __name__=="__main__":
    main()
