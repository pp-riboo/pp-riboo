"""Audit whether this downloaded official source contains fresh independent groups."""
from pathlib import Path
from collections import Counter
import hashlib
import json

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"assembly_errors"


def main():
    rows=json.loads((OLD/"prepared/records.json").read_text())
    annotations=json.loads((OLD/"assembly_states_errors.tar.labels.json").read_text())
    old_groups={r["recording"] for r in rows}
    clean_groups=set()
    rejected=Counter()
    for i,name in enumerate(annotations["images"]):
        if annotations["intended"][i] not in [8,18]:continue
        group=name.rsplit("_",1)[0]
        if annotations["clean"][i]==1:clean_groups.add(group)
        elif group not in old_groups:rejected[(group,str(annotations["error_cat"][i]))]+=1
    report={"source":"IndustReal error extension v2 already downloaded",
        "source_annotation_sha256":hashlib.sha256((OLD/"assembly_states_errors.tar.labels.json").read_bytes()).hexdigest(),
        "supported_states":[8,18],"eligible_error_recordings":sorted(clean_groups),
        "eligible_recordings_not_in_v1":sorted(clean_groups-old_groups),
        "new_recordings_excluded_clean0":[{"recording":k[0],"error_category":k[1],"frames":v} for k,v in sorted(rejected.items())],
        "new_downloads":0,"new_independent_final_test_claimed":False,
        "decision":"Do not relabel obscured/unclean frames or reuse adjacent frames as a new independent test. Need new participants/recordings with both normal/error at each supported state.",
        "visual_examples_reviewed":["images/errors/01_assy_0_1_000244.jpg","images/normal/test-00048491.jpg","images/errors/27_main_3_1_000356.jpg"],
        "visual_observations":"Assembly occupies part of wide frame; loose parts, instructions and hands are visible. These are possible confounds, not proof of a causal background shortcut."}
    (ROOT/"source-audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"eligible_recordings":len(clean_groups),"new_eligible_recordings":len(clean_groups-old_groups),"excluded":report["new_recordings_excluded_clean0"]},indent=2))


if __name__=="__main__":main()
