"""Read completed photo-level evaluations and compare decisions on identical images."""
from collections import Counter
from itertools import groupby
from pathlib import Path
from statistics import median
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "real_v51_eval"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def separation(examples, field):
    """AUROC and non-interpolated AP; equal scores always form a single block."""
    pairs = sorted(((row[field], row["old_top_correct"]) for row in examples if row[field] is not None), reverse=True)
    assert all(math.isfinite(score) for score, _ in pairs)
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    hits = seen = 0
    ap = wins = 0.
    for _, group in groupby(pairs, key=lambda pair: pair[0]):
        labels = [label for _, label in group]
        p, n = sum(labels), len(labels) - sum(labels)
        wins += n * (hits + p / 2)
        seen += p + n
        hits += p
        ap += p * hits / seen
    def center(label):
        values = [score for score, truth in pairs if truth == label]
        return median(values) if values else None
    return dict(positives=positives, negatives=negatives,
                auroc=wins/(positives*negatives) if positives and negatives else None,
                average_precision=ap/positives if positives else None,
                correct_median=center(True), incorrect_median=center(False))


def outcome(metric):
    if metric["abstained"]:
        return "held"
    return "correct" if metric["iou"] >= .5 else "wrong"


def summarize(rows):
    previously_rejected = [row for row in rows if row["old_top_correct"] and row["v50"] == "held"]
    returns = Counter(row["v51"] for row in previously_rejected)
    transitions = Counter((row["v50"], row["v51"]) for row in rows)
    stages = {}
    for method in ("v50", "v51"):
        counts = Counter()
        for row in rows:
            decision = row[method]
            if not row["good_available"]:
                stage = "no_correct_proposal"
            elif not row[method + "_top_correct"]:
                stage = "correct_proposal_ranked_below_first"
            else:
                stage = "first_proposal_correct"
            counts[stage, decision] += 1
        stages[method] = {stage: {decision: counts[stage, decision] for decision in ("correct", "wrong", "held")}
                          for stage in ("no_correct_proposal", "correct_proposal_ranked_below_first", "first_proposal_correct")}
    return dict(
        images=len(rows), without_proposals=sum(row["old_score"] is None for row in rows),
        v50_correct_top_previously_rejected=len(previously_rejected),
        v51_decisions_in_that_group={key: returns[key] for key in ("held", "correct", "wrong")},
        same_index_correct_recovered=sum(row["v51"] == "correct" and row["same_index"] for row in previously_rejected),
        transitions={a: {b: transitions[a,b] for b in ("held","correct","wrong")}
                     for a in ("held","correct","wrong")},
        separation_on_fixed_v50_top={name: separation(rows, name) for name in ("old_score", "new_score")},
        decision_by_stage=stages,
    )


def main():
    predictions = EVAL / "predictions.json"
    comparison = EVAL / "comparison.json"
    for artifact, lock_name in [(predictions, "predictions-frozen.json"), (comparison, "evaluation-frozen.json")]:
        expected = read(EVAL/lock_name)["files"][artifact.name]
        assert digest(artifact) == expected
    truth = {row["id"]: row for row in read(comparison)["rows"]}
    rows = []
    for row in read(predictions)["rows"]:
        metric = truth[row["id"]]
        old = row["v50_scores"]
        new = row["v51_scores"]
        assert len(old) == len(new) == len(row["candidates"])
        old_top = max(range(len(old)), key=old.__getitem__) if old else None
        rows.append(dict(id=row["id"], scope=row["scope"],
                         good_available=metric["best_iou"] >= .5,
                         v50_top_correct=metric["v50"]["top_iou"] >= .5,
                         v51_top_correct=metric["v51"]["top_iou"] >= .5,
                         old_top_correct=metric["v50"]["top_iou"] >= .5,
                         same_index=row["v51_index"] == old_top,
                         old_score=old[old_top] if old else None, new_score=new[old_top] if new else None,
                         v50=outcome(metric["v50"]), v51=outcome(metric["v51"])))
    result = {scope: summarize([r for r in rows if r["scope"] == scope]) for scope in sorted({r["scope"] for r in rows})}
    result["all"] = summarize(rows)
    output = dict(scope="paired confidence on exactly the frozen v50 top candidate per image",
                  prediction_sha256=digest(predictions), comparison_sha256=digest(comparison),
                  summaries=result)
    (HERE/"paired.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
