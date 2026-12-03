"""Evaluate uncapped v52B on the exact RGBs, candidates, and pose criteria frozen by v52A."""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
A=RESEARCH/"v52_eval"
BASE=RESEARCH/"v52_detector"
B=BASE/"uncapped"
sys.path.insert(0,str(A))
from protocol import digest, read, write

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def check_files(folder, lock):
    for name,expected in lock["files"].items():
        assert digest(folder/name)==expected,name

def check_a():
    rank=read(A/"ranking-frozen.json");pose=read(A/"predictions-frozen.json")
    check_files(A,rank)
    assert digest(A/"ranking-frozen.json")==pose["ranking"]
    assert digest(A/"predictions.json")==pose["predictions"]
    return rank,pose

def rank():
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    assert not (HERE/"ranking-frozen.json").exists()
    a_lock,_=check_a()
    b_lock=read(B/"frozen.json")
    check_files(B,b_lock)
    assert b_lock["original_freeze"]==digest(BASE/"frozen.json")==a_lock["models"]["v52"]
    for name in ("score.py","pose.py","protocol.json"):
        shutil.copyfile(A/name,HERE/name)
        assert digest(A/name)==digest(HERE/name)
    write(HERE/"inputs-frozen.json",dict(A_ranks=digest(A/"ranking-frozen.json"),A_poses=digest(A/"predictions-frozen.json"),
        B_model=digest(B/"frozen.json"),selection_sha256=digest(B/"selection-rule.json"),
        source=digest(Path(__file__)),same_proposals_required=True,answers_read=False,
        evaluate_both_arms=True,scope="v52 key inside B-only predictions denotes unbounded v52B; v52_original_boxes denotes B on the original prefix."))
    sys.path[:0]=[str(B),str(BASE),str(RESEARCH/"real_v51"),str(RESEARCH/"proposals_v49_native")]
    import runtime_b,runtime49
    runtime49.setup(5206)
    recent=runtime_b.Matcher52B()
    detector=runtime49.old.load_selected()[0]
    generator=runtime49.ProposalGenerator(use_sam=True)
    generator.generate.__globals__["HERE"]=HERE
    (HERE/"sam-cache").mkdir(exist_ok=True)
    for p in (A/"sam-cache").glob("*.npz"):
        dest=HERE/"sam-cache"/p.name
        if not dest.exists():shutil.copyfile(p,dest)
    a_rows=read(A/"ranking.json")["rows"]
    for key in sorted({r["model"] for r in a_rows}):
        recent.bank(key,[RESEARCH/f"resources_v42/cache/{key}/templates/{i:03d}-0.png" for i in range(72)])
    rows=[]
    with torch.inference_mode():
        for row in a_rows:
            image=RESEARCH/row["image"];assert digest(image)==row["image_sha256"]
            rgb=np.asarray(Image.open(image).convert("RGB"));h,w=rgb.shape[:2]
            small=cv2.resize(rgb,(256,256))
            prob=detector.probabilities(torch.from_numpy(small.copy()).permute(2,0,1)[None])[0]
            orig=generator.generate(rgb,prob,detector.proposals(small,prob,.5))
            assert len(orig)==row["original_count"]
            methods={k:row["methods"][k] for k in ("v50","v51")}
            for name,expand in (("v52",True),("v52_original_boxes",False)):
                result=recent.analyze(rgb,orig,prob,row["model"],expand=expand)
                boxes=[(np.asarray(p["box"])*np.array([w,h,w,h])/256).tolist() for p in result["proposals"]]
                assert boxes==(row["candidates"] if expand else row["candidates"][:len(orig)])
                scores=np.asarray(result["scores"],dtype=float)
                assert len(scores)==len(boxes) and np.isfinite(scores).all()
                i=result["index"];should=int(scores.argmax()) if len(scores) and scores.max()>=recent.gate else None
                assert i==should
                methods[name]=dict(scores=scores.tolist(),index=i)
            rows.append(dict(row,methods=methods))
            if len(rows)%32==0: print("B ranked",len(rows),flush=True)
    write(HERE/"ranking.json",dict(rows=rows))
    write(HERE/"ranking-frozen.json",dict(models=dict(a_lock["models"],v52=digest(B/"frozen.json")),
        protocol=digest(HERE/"protocol.json"),files={k:digest(HERE/k) for k in ("run.py","ranking.json","score.py","pose.py","inputs-frozen.json","protocol.json")},
        identical_to_A_boxes=len(rows),answers_read=False))
    print("B ranking fixed",len(rows),flush=True)

def pose():
    check_a()
    exact=module("v52a_pose_source",HERE/"pose.py");exact.HERE=HERE;exact.MODEL=B
    exact.main()
    print("A and B pose predictions fixed",flush=True)

def score():
    # Start this command only after the project owner releases the score stage.
    _,ap=check_a()
    bp=read(HERE/"predictions-frozen.json")
    assert digest(HERE/"predictions.json")==bp["predictions"]
    assert digest(B/"frozen.json")==bp["frozen_model"] and digest(BASE/"frozen.json")==ap["frozen_model"]
    al=read(A/"evaluation-frozen.json")
    assert digest(A/"comparison.json")==al["comparison"] and digest(A/"predictions-frozen.json")==al["predictions"]
    a=read(A/"comparison.json")
    fresh={r["id"] for r in read(A/"protocol.json")["fresh"]}
    dest=HERE/"answers";dest.mkdir(exist_ok=True)
    for row in a["annotations"]:
        if row["id"] in fresh:
            name=row["id"]+".json"
            assert digest(A/"answers"/name)==row["sha256"]
            shutil.copyfile(A/"answers"/name,dest/name)
    assert digest(HERE/"score.py")==digest(A/"score.py")
    exact=module("v52a_score_source",HERE/"score.py");exact.HERE=HERE;exact.MODEL=B
    exact.main()
    b=read(HERE/"comparison.json")
    assert a["annotations"]==b["annotations"] and len(b["rows"])==134
    for ar,br in zip(a["rows"],b["rows"]):
        assert all(ar[k]==br[k] for k in ("id","scope","original","added","uniform_correct"))
        for name in ("v50","v51"):
            assert ar["methods"][name]==br["methods"][name]
        assert ar["methods"]["v52"]["available"]==br["methods"]["v52"]["available"]
    result={}
    for scope in ("previous112","previous8","regression120","fresh14"):
        left,right=a["summary"][scope],b["summary"][scope]
        result[scope]={"v50":left["v50"],"v51":left["v51"],"v52A":left["v52"],"v52B":right["v52"],
            "v52A_original_boxes":left["v52_original_boxes"],"v52B_original_boxes":right["v52_original_boxes"],
            "A_rescue":left["candidate_rescue"],"B_rescue":right["candidate_rescue"]}
    write(HERE/"comparison-arms.json",dict(scope="same RGB, original and expanded proposals, comparator outputs, annotations and scoring definitions",
         models={"v52A":digest(BASE/"frozen.json"),"v52B":digest(B/"frozen.json")},summaries=result,
         prior_and_fresh_distinct_sources=False,app_applied=False,unchanged_after_evaluation=True))
    print("Pairwise B verified; A/B comparison saved",flush=True)

if __name__=="__main__":
    multiprocessing.freeze_support()
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["rank","pose","score"])
    {"rank":rank,"pose":pose,"score":score}[parser.parse_args().action]()
