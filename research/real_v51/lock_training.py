"""Record the experiment recipe and immutable inputs before optimization."""
import json
from pathlib import Path
from hashlib import sha256

ROOT=Path(__file__).resolve().parent
RESEARCH=ROOT.parent


def digest(path):
    hasher=sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    assert (ROOT/"data-lock.json").is_file()
    required=["runtime51.py","prepare.py","extra_real.py","train.py"]
    extra={name:digest(ROOT/name) for name in ["extra.pt","extra-rows.json","extra-usage.json"]}
    configuration=dict(model="48x16 evidence MLP; both visual encoders and v50 head frozen",
        seed=5102,epochs=36,batch_size=32,learning_rate=.001,weight_decay=.0005,
        partial_or_wrong_candidate="real proposed bbox IoU below 0.5 for requested CAD",
        loss="Per-request balanced positive/negative BCE + 0.5 hardest within-scene ranking + 0.75 cross-scene hardest-positive/negative pair logistic loss",
        epoch_selection="tie-aware top-choice average precision times raw recall over selection structures. Earliest tied epoch.",
        calibration="Distinct top-score midpoints, maximize correct under original v50 false acceptance count, tie lower wrong then larger gate",
        threshold_only_control="Use the same calibration procedure and error-count budget on frozen v50 scores.",
        eval_scope="train on MobileBrick real scenes and MOST verified loose-brick training scenes only. Fixed models scored before reading new evaluation answers.",
        data_freeze_sha256=digest(ROOT/"data-lock.json"),
        evaluation_selection_sha256=digest(RESEARCH/"real_v51_eval/selection-frozen.json"),
        external_absent_split_sha256=digest(RESEARCH/"real_v51_data/split-lock.json"),
        external_absent_holdout_manifest_sha256=digest(RESEARCH/"real_v51_data/holdout-loose.json"),
        v49_freeze_sha256=digest(RESEARCH/"proposals_v49_native/frozen.json"),
        v50_freeze_sha256=digest(RESEARCH/"target_v50_calibrated/frozen.json"),
        sources={name:digest(ROOT/name) for name in required},extra=extra)
    with (ROOT/"training-plan.json").open("x",encoding="utf-8") as stream:
        json.dump(configuration,stream,indent=2)


if __name__=="__main__":
    main()
