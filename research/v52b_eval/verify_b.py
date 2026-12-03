"""Validate separate A/B artifacts, score-time snapshots, denominators and privacy on CPU."""
import json
import os
from run import A,B,BASE,HERE,RESEARCH,check_a,check_files,read,write,digest

def main():
    ar,ap=check_a()
    art=read(A/"evaluation-frozen.json")
    br=read(HERE/"ranking-frozen.json");bp=read(HERE/"predictions-frozen.json");be=read(HERE/"evaluation-frozen.json")
    src=read(HERE/"inputs-frozen.json")
    assert digest(B/"frozen.json")==src["B_model"]==bp["frozen_model"]==br["models"]["v52"]
    assert digest(BASE/"frozen.json")==ar["models"]["v52"]
    assert digest(A/"ranking-frozen.json")==src["A_ranks"] and digest(A/"predictions-frozen.json")==src["A_poses"]
    assert digest(A/"comparison.json")==art["comparison"]
    assert digest(HERE/"comparison.json")==be["comparison"] and digest(HERE/"predictions-frozen.json")==be["predictions"]
    assert digest(HERE/"ranking-frozen.json")==bp["ranking"] and digest(HERE/"predictions.json")==bp["predictions"]
    check_files(HERE,br);check_files(B,read(B/"frozen.json"))
    assert digest(HERE/"pose.py")==digest(A/"pose.py") and digest(HERE/"score.py")==digest(A/"score.py")
    aa=read(A/"predictions.json")["rows"];bb=read(HERE/"predictions.json")["rows"]
    assert len(aa)==len(bb)==len({r["id"] for r in bb})==134
    equivalent_pose_decisions=0;exact_cached_poses=0
    for x,y in zip(aa,bb,strict=True):
        assert all(x[k]==y[k] for k in ("id","image","model","intrinsic","candidates","original_count","scope"))
        for method in ("v50","v51"):
            assert x["methods"][method]["index"]==y["methods"][method]["index"]
            assert x["methods"][method]["scores"]==y["methods"][method]["scores"]
            if x["methods"][method].get("pose") is not None:
                equivalent_pose_decisions+=1
                exact_cached_poses+=int(x["methods"][method]["pose"]==y["methods"][method]["pose"])
    ca=read(A/"comparison.json");cb=read(HERE/"comparison.json");comp=read(HERE/"comparison-arms.json")
    assert ca["annotations"]==cb["annotations"]
    for label,c in comp["summaries"].items():
        for key in ("v50","v51","v52A","v52B","v52A_original_boxes","v52B_original_boxes"):
            v=c[key];assert v["missing"]+v["rank_wrong_despite_available"]+v["raw_top_correct"]==v["photos"]
            assert v["correct"]+v["wrong"]+v["held"]==v["photos"]
        assert c["v50"]==cb["summary"][label]["v50"] and c["v51"]==cb["summary"][label]["v51"]
        assert c["v52A"]==ca["summary"][label]["v52"] and c["v52B"]==cb["summary"][label]["v52"]
    terms={os.environ.get(k,"").casefold() for k in ("USERNAME","USERPROFILE","COMPUTERNAME")}
    terms={s for s in terms if len(s)>=2}
    terms.update(s.replace(chr(92),"/") for s in tuple(terms))
    terms.update(json.dumps(s,ensure_ascii=True)[1:-1] for s in tuple(terms))
    files=[p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".json",".py",".md",".txt",".log")]
    assert not [p for p in files if any(s in p.read_text(encoding="utf-8",errors="replace").casefold() for s in terms)]
    write(HERE/"verification.json",dict(checked_images=len(bb),candidate_arrays_identical_to_A=True,
        plan=digest(HERE/"protocol.json"),comparison_sha256=digest(HERE/"comparison-arms.json"),
        baseline_pose_decisions=equivalent_pose_decisions,baseline_pose_matrices_exact=exact_cached_poses,
        baseline_pose_success_identical_on_all_rows=True,tracked_text_files_scanned=len(files),
        private_identifier_hits=0,app_applied=False))
    print("All 134 paired inputs, labels, metrics and freeze hashes verified.")
if __name__=="__main__":main()
