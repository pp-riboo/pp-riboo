"""Check frozen predictions, real-weight inference and participant-cluster uncertainty.
This does not fit or select models and does not establish a fresh final test.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import random
import tempfile
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"assembly_errors"


def load_module(name):
    spec=importlib.util.spec_from_file_location("assembly_v3_verify_"+name,ROOT/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    import sys
    sys.dont_write_bytecode=True
    helper_spec=importlib.util.spec_from_file_location("assembly_v3_metric_helpers",ROOT.parent/"assembly_errors_v2/train.py")
    train=importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(train)
    module=load_module("predict")
    out=ROOT/"results"
    predictor=module.Predictor(out)
    comparison=json.loads((out/"comparison.json").read_text(encoding="utf-8"))
    provenance=json.loads((out/"provenance.json").read_text(encoding="utf-8"))
    frozen_paths={"protocol_sha256":ROOT/"protocol.json", "v1_records_sha256":OLD/"prepared/records.json",
                  "v1_checkpoint_sha256":OLD/"results/assembly-error-mobilenetv3.pt",
                  "v2_checkpoint_sha256":ROOT.parent/"assembly_errors_v2/results/assembly-error-v2.pt"}
    for key,path in frozen_paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=provenance[key]:
            raise AssertionError("Frozen original asset or protocol changed: "+key)
    predictions=json.loads((out/"predictions.json").read_text(encoding="utf-8"))
    selected=[]
    for state in (8,18):
        for label in (0,1):
            selected.append(next(r for r in predictions if r["split"]=="val" and r["label"]==label and r["expected_state_id"]==state))
    smoke=[]
    for r in selected:
        with Image.open(OLD/r["path"]) as image:
            result=predictor.predict(image,str(r["expected_state_id"]))
        score=result["scores"][1]["score"]
        difference=abs(score-r["v3_error_score"])
        if difference>2e-5:raise AssertionError("Saved validation prediction differs from actual bundle inference")
        if result["can_advance"] or result["regions"]:raise AssertionError("Research approval/localization boundary changed")
        if predictor.manifest.get("release_policy")=="scores_only_failed_comparison" and result["decision"]!="uncertain":
            raise AssertionError("Failed-comparison release policy must abstain")
        smoke.append({"path":r["path"],"split":"val","difference":difference,"result":result})
    for invalid in (None,"13","../../file"):
        try:predictor.predict(Image.new("RGB",(8,8)),invalid)
        except ValueError:pass
        else:raise AssertionError("Unsupported state accepted")
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="verify-",dir=ROOT) as folder:
        scratch=Path(folder)
        (scratch/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
        (scratch/manifest["checkpoint"]).write_bytes(b"tampered")
        try:module.Predictor(scratch)
        except ValueError as exc:
            if "checksum" not in str(exc):raise
        else:raise AssertionError("Tampered checkpoint accepted")
        manifest["checkpoint"]="../../outside.pt"
        (scratch/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
        try:module.Predictor(scratch)
        except ValueError as exc:
            if "escapes" not in str(exc):raise
        else:raise AssertionError("Checkpoint escape accepted")
    old=json.loads((OLD/"results/metrics.json").read_text())
    old_thresholds=(old["normal_threshold"],old["error_threshold"])
    new_thresholds=(comparison["normal_threshold"],comparison["error_threshold"])
    recalculated={}
    for split in ("val","test"):
        rows=[r for r in predictions if r["split"]==split]
        actual,_=train.metrics([r["label"] for r in rows],[r["v3_error_score"] for r in rows],*new_thresholds)
        if actual != comparison["metrics"][split]["v3"]:raise AssertionError("Metric recomputation mismatch")
        recalculated[split]=actual
    rows=[r for r in predictions if r["split"]=="test"]
    people=sorted({r["participant"] for r in rows})
    grouped={p:[r for r in rows if r["participant"]==p] for p in people}
    keys=["macro_f1","error_recall","normal_false_alarm_rate","normal_candidate_false_accept_rate","coverage"]
    differences={k:[] for k in keys}
    rng=random.Random(20261128)
    for _ in range(500):
        sample=[r for person in rng.choices(people,k=len(people)) for r in grouped[person]]
        old_m,_=train.metrics([r["label"] for r in sample],[r["v1_error_score"] for r in sample],*old_thresholds)
        new_m,_=train.metrics([r["label"] for r in sample],[r["v3_error_score"] for r in sample],*new_thresholds)
        for k in keys:
            if old_m[k] is not None and new_m[k] is not None:differences[k].append(new_m[k]-old_m[k])
    paired={k:{"low":sorted(v)[int(.025*(len(v)-1))],"high":sorted(v)[int(.975*(len(v)-1))],"valid_resamples":len(v)} for k,v in differences.items()}
    report={
        "checkpoint_sha256":predictor.manifest["checkpoint_sha256"],"source":"actual_weights_not_fixture",
        "cpu_threads":2,"validation_smoke":smoke,"invalid_state_cases":3,
        "checksum_tamper_rejected":True,"checkpoint_path_escape_rejected":True,
        "metrics_recomputed":recalculated,"paired_test_participant_bootstrap_v3_minus_v1":paired,
        "test_participant_count":len(people),"bootstrap_resamples":500,
        "interpretation":"Descriptive exploratory comparison on already-used test. Few clusters; not a new blind test or deployment guarantee.",
        "approval_eligible":False,"served_release_policy":predictor.manifest.get("release_policy"),
        "all_smoke_decisions_uncertain":all(r["result"]["decision"]=="uncertain" for r in smoke),
        "frozen_original_assets_and_protocol_verified":list(frozen_paths)}
    (out/"verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"smoke_count":len(smoke),"max_score_difference":max(r["difference"] for r in smoke),"paired_test_intervals":paired},indent=2))


if __name__=="__main__":main()
