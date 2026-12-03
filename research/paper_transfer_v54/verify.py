"""Read-only verification of stored results; does not modify weights or retune gates."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image

import fold_errors
import stage

HERE=Path(__file__).resolve().parent


def image_digest(path):
    with Image.open(path) as image:
        pixels=image.convert("RGB")
        return hashlib.sha256(str(pixels.size).encode()+pixels.tobytes()).hexdigest()


def main():
    frozen=stage.read(HERE/"frozen.json")
    scored=stage.read(HERE/"evaluation.json")
    assert frozen["updates"]>0 and frozen["changed_parameter_tensors"]>0
    assert frozen["model_sha256"]==scored["model_sha256"]==stage.sha(HERE/"model.pt")
    folds=stage.read(HERE/"fold-frozen.json");fold_score=stage.read(HERE/"fold-evaluation.json")
    assert folds["gpu_updates"]>0 and folds["changed_tensors"]>0
    assert folds["model_sha256"]==fold_score["model_sha256"]==stage.sha(HERE/"fold-model.pt")
    assert not any(r["app_applied"] for r in (frozen,scored,folds,fold_score))
    fp=stage.predict(stage.PUBLIC/"extracted/rocket/06.jpg","rocket")
    assert not fp["can_advance"] and len(set(fp["candidate_steps"]))==3
    rows=fold_errors.read(fold_errors.AREA/"records.json")["records"]
    rows=[r for r in rows if r["model_key"].startswith("paper-")]
    first=next(row for row in rows if row["split"]=="dev" and row["guide_id"]=="paper-house" and row["kind"]=="underfold")
    error_hint=fold_errors.predict(fold_errors.AREA/first["image"],first["model_key"])
    assert error_hint["stage"]==first["model_key"] and not error_hint["can_advance"] and not error_hint["real_photo_validated"]
    owners=defaultdict(set);by_hash={}
    for row in rows:
        path=fold_errors.AREA/row["image"]
        key=image_digest(path)
        owners[key].add(row["split"])
        by_hash[row["id"]]=key
    overlap={h for h,splits in owners.items() if len(splits)>1}
    counts={role:sum(r["split"]==role and by_hash[r["id"]] in overlap for r in rows) for role in ("train","dev","test")}
    print(json.dumps(dict(weight_hashes_verified=True,public_stage_smoke=fp,synthetic_hint_smoke=error_hint,
        render_cross_split_identical_pixel_hashes=len(overlap),render_records_in_overlap=counts)))
    return 0


if __name__=="__main__":
    sys.exit(main())
