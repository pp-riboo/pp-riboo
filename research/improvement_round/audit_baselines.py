"""Verify preservation of previous models; summarize facts, not causal proof."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

AREA = Path(__file__).resolve().parent
ROOT = AREA.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    locked = read(AREA / "baseline-lock.json")
    checked = []
    for row in locked["files"]:
        actual = hashlib.sha256((ROOT / row["path"]).read_bytes()).hexdigest()
        if actual != row["sha256"]:
            raise RuntimeError("Previous artifact changed: " + row["path"])
        checked.append(row["path"])

    assembly = read(ROOT / "research/assembly_errors/results/predictions.json")
    video = read(ROOT / "research/video_errors/results/predictions.json")
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "previous_artifacts_unchanged": checked,
              "scope": "Facts from previous runs; hypotheses are not established causal effects.",
              "assembly_splits": {}, "video_splits": {}}
    for split in ("train", "val", "test"):
        a = [r for r in assembly if r["split"] == split]
        report["assembly_splits"][split] = {
            "photos": len(a), "participants": len({r["participant"] for r in a}),
            "normal": sum(r["label"] == 0 for r in a),
            "error": sum(r["label"] == 1 for r in a),
            "error_subtypes": dict(Counter(str(r["source_error_category"]) for r in a if r["label"] == 1)),
            "states": {str(s): dict(Counter(str(r["label"]) for r in a if r["expected_state_id"] == s))
                       for s in sorted({r["expected_state_id"] for r in a})}}
        v = [r for r in video if r["split"] == split]
        report["video_splits"][split] = {
            "clips": len(v), "source_videos": len({r["group_id"] for r in v}),
            "normal": sum(r["label"] == 0 for r in v), "mistake": sum(r["label"] == 1 for r in v)}
    report["hypotheses_to_test"] = [
        "IndustReal validation contains an error subtype absent from training; original test does not measure that shift.",
        "Small supervised sample counts and high-capacity heads can cause overfitting; compare lower-capacity regularized methods.",
        "Full-frame patch scores can respond to background and viewpoint rather than missing bricks; compare object/normal-reference features.",
        "Progress labels and struggle labels are not physical assembly-error ground truth; do not relabel them."]
    report["evaluation_rules"] = [
        "Original observed test sets are paired reused benchmarks, not untouched generalization claims.",
        "Fit and tune only on training/validation; retain all tested candidate and failed results.",
        "Evaluate any newly designated LEGO categories only after locking the method and thresholds.",
        "Report error recall together with false alarms, false normal candidates and coverage.",
        "A zero false-accept count with zero decisions does not establish usable or safe approval."]
    (AREA / "diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"unchanged_artifacts": len(checked),
                      "assembly_splits": report["assembly_splits"],
                      "video_splits": report["video_splits"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
