"""Choose evaluation frames from public path metadata before model development."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PRIOR = RESEARCH / "real_v51_eval"
MODEL = RESEARCH / "v52_detector"
sys.path.insert(0, str(PRIOR))
from select_fresh import RAW_PATH, AXES, MODELS, frame_key
from shared_eval import read, write, digest


def main():
    destination = HERE / "protocol.json"
    if destination.exists():
        raise RuntimeError("Evaluation selection already fixed")
    tree = read(RESEARCH / "external_v18/source/PIXIE-dataset-tree.json")
    entries = {r["path"]:r for r in tree["tree"] if RAW_PATH.fullmatch(r["path"])}
    v50 = read(RESEARCH / "target_v50_eval/evaluation-selection.json")
    used = {r["path"] for r in v50["fresh_cases"]}
    for record in v50["prior_metadata"]:
        path = RESEARCH / record["path"]
        assert digest(path) == record["sha256"]
        used.update(RAW_PATH.findall(path.read_text(encoding="utf-8").replace(chr(92), "/")))
    local = RESEARCH / "external_v18/public/pixie"
    used.update(p.relative_to(local).as_posix() for p in (local/"dataset").rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".png"})
    used.update(r["source"] for r in read(PRIOR/"evaluation-selection.json")["cases"])
    used.intersection_update(entries)
    previous_blobs = {entries[p]["sha"] for p in used}
    neighbors = defaultdict(list)
    for path in used:
        folder, number = frame_key(path)
        if number is not None:
            neighbors[folder].append(number)
    groups = defaultdict(list)
    for path, item in entries.items():
        if path in used or item["sha"] in previous_blobs:
            continue
        folder, number = frame_key(path)
        if number is None:
            continue
        gap = min((abs(number - n) for n in neighbors[folder]), default=100000)
        if gap < 2:
            continue
        _, model, _, subfolder, _ = path.split("/")
        condition = re.sub(r"_?\d+$", "", subfolder)
        tie = hashlib.sha256(("v52/"+path).encode()).hexdigest()
        groups[model, condition].append((gap, tie, item))
    fresh = []
    for model in MODELS:
        for condition in AXES:
            candidates = groups[model,condition]
            if candidates:
                gap, _, item = max(candidates, key=lambda r:r[:2])
                fresh.append(dict(id=f"{model}-{condition}-v52", model=model, condition=condition,
                    source=item["path"], size=item["size"], blob_sha=item["sha"], nearest_prior_frame=gap))
    assert fresh and len({r["blob_sha"] for r in fresh}) == len(fresh)
    write(destination, dict(fresh=fresh, previous_paths=len(used), commit=tree["sha"],
        regression_predictions=digest(PRIOR/"predictions.json"), protocol_source=digest(Path(__file__)),
        raw_rgb="Use historical orientation for comparability. Report orientation count.",
        fresh_scope="Unseen frames of existing 4 products. One per available product/condition with gap >=2. No substitution or image selection by answers.",
        criteria=["Correct candidate available (IoU >= 0.5), no loss of original candidates",
            "Correct proposal available but wrong raw first choice, and normalized success among those available",
            "v52 ranking on original candidates only vs expanded, and formerly missing candidates rescued at rank 1",
            "Final correct accepted, wrong accepted, abstained and frozen MegaPose successes",
            "Practical improvement: more correct accepts without more false accepts than v51"],
        freeze_before_answers=True, fresh_scene_or_product_independence=False, modify_app=False))
    print("Fixed previous120 and", len(fresh), "fresh images from",len(used),"previous paths")


if __name__ == "__main__":
    main()
