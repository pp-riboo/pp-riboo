"""Compare candidate availability and v50 raw ranking on target-present real photos."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "real_v51"
EVAL = HERE.parent / "real_v51_eval"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def sample(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    assert len(labels) == len(scores) and np.isfinite(scores).all()
    return dict(count=len(labels), good=int(labels.sum()),
                raw_correct=bool(len(labels) and labels[scores.argmax()]))


def summarize(rows):
    missing = sum(x["good"] == 0 for x in rows)
    wrong_with_good = sum(x["good"] > 0 and not x["raw_correct"] for x in rows)
    hit = sum(x["raw_correct"] for x in rows)
    assert len(rows) == missing+wrong_with_good+hit
    return dict(target_present_real_photos=len(rows), median_candidates=median(x["count"] for x in rows),
                median_incorrect_candidates=median(x["count"]-x["good"] for x in rows),
                good_candidate_absent=missing, good_available_but_wrong_v50_raw_top=wrong_with_good,
                v50_raw_top_incorrect_total=missing+wrong_with_good, v50_raw_top_correct=hit)


def main():
    groups = defaultdict(list)
    files = {}
    for folder, lock_name, names in [
        (TRAIN, "data-lock.json", ["rows.json", "data.pt"]),
        (EVAL, "evaluation-frozen.json", ["comparison.json", "predictions-frozen.json"]),
        (EVAL, "predictions-frozen.json", ["predictions.json"])
    ]:
        lock = read(folder / lock_name)
        files[f"{folder.name}/{lock_name}"] = sha(folder/lock_name)
        for name in names:
            digest=sha(folder/name)
            assert digest == lock["files"][name], name
            files[f"{folder.name}/{name}"] = digest
    training = torch.load(TRAIN / "data.pt", weights_only=True, map_location="cpu")
    for r in read(TRAIN / "rows.json"):
        if r["present"]:
            section = slice(r["start"],r["end"])
            groups[r["role"]].append(sample(training["iou"][section].numpy()>=.5,
                                             training["v50"][section].numpy()))
    prediction = {r["id"]:r for r in read(EVAL/"predictions.json")["rows"]}
    for r in read(EVAL/"comparison.json")["rows"]:
        s = sample(r["candidate_correct"], prediction[r["id"]]["v50_scores"])
        assert s["raw_correct"] == (r["v50"]["top_iou"]>=.5)
        groups[r["scope"]].append(s)
    summary = {key:summarize(rows) for key,rows in groups.items()}
    summary["development_combined"] = summarize(groups["selection"]+groups["calibration"])
    report=dict(source_sha256=files,script_sha256=sha(Path(__file__)),groups=summary,
        scope="Only known target-present images, all actual generated candidates. IoU>=0.5. Threshold-free v50 top candidate.",
        label_definitions="MobileBrick visible silhouette box; PIXIE full projected CAD box.",
        excludes="Wrong CAD requests on the same MobileBrick photos, MOST assembly-absent requests. No synthesis.",
        diagnostic_only=True,model_or_policy_changed=False)
    (HERE/"stage-difficulty.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
