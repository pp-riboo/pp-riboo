"""Score frozen detections, with separate coverage, ranking and gate errors."""
from pathlib import PurePosixPath
from collections import Counter
import sys
import hashlib
import numpy as np
import cv2
from PIL import Image
from protocol import HERE,RESEARCH,MODEL,PRIOR,read,write,digest
from acquire import public_blob
from score51 import overlap, average_precision, pair_auroc


def rectangle_cad(vertices, gt, k):
    rotation=cv2.Rodrigues(np.array(gt["rvec"]))[0]
    translation=np.array(gt["tvec"])
    camera=vertices@rotation.T+translation
    pixels=camera@k.T
    points=pixels[camera[:,2]>0,:2]/pixels[camera[:,2]>0,2:]
    return np.r_[points.min(0),points.max(0)], rotation, translation


def halton(index, base):
    total=0.
    factor=1.
    while index:
        factor/=base
        index, digit=divmod(index,base)
        total+=digit*factor
    return total


def uniform_controls(count, width, height):
    """One fixed geometry-only search with exactly as many new windows."""
    for i in range(1,count+1):
        span=.10+.65*halton(i,5)
        aspect=2.0**(2*halton(i,7)-1)
        w,h=min(.92,span*aspect**.5),min(.92,span/aspect**.5)
        x=(1-w)*halton(i,2)
        y=(1-h)*halton(i,3)
        yield [x*width,y*height,(x+w)*width,(y+h)*height]


def metrics(rows):
    summary={}
    for name in ("v50","v51","v52_original_boxes","v52"):
        chosen=[r["methods"][name] for r in rows]
        count=Counter(c["result"] for c in chosen)
        available=sum(c["available"] for c in chosen)
        ranked=sum(c["top_correct"] for c in chosen)
        mixed=[c["within_auc"] for c in chosen if c["within_auc"] is not None]
        summary[name]=dict(photos=len(rows),available=available,missing=len(rows)-available,
            raw_top_correct=ranked,rank_wrong_despite_available=available-ranked,
            conditional_rank_accuracy=ranked/available if available else None,
            good_top_held=sum(c["top_correct"] and c["result"]=="held" for c in chosen),
            correct=count["correct"],wrong=count["wrong"],held=count["held"],
            pose_success=sum(c["pose_success"] for c in chosen) if name!="v52_original_boxes" else None,
            within_photo_mean_auroc=float(np.mean(mixed)) if mixed else None)
    for a in ("v50","v51"):
        subgroup=[r for r in rows if r["methods"][a]["available"] and not r["methods"][a]["top_correct"]]
        summary[a+"_selection_failures"]=dict(count=len(subgroup),
            v52_raw_correct=sum(r["methods"]["v52"]["top_correct"] for r in subgroup),
            v52_correct_accepted=sum(r["methods"]["v52"]["result"]=="correct" for r in subgroup))
    missing=[r for r in rows if not r["methods"]["v50"]["available"]]
    summary["candidate_rescue"]=dict(formerly_missing=len(missing),
        newly_available=sum(r["methods"]["v52"]["available"] for r in missing),
        newly_top_correct=sum(r["methods"]["v52"]["top_correct"] for r in missing),
        newly_accepted=sum(r["methods"]["v52"]["result"]=="correct" for r in missing),
        equal_budget_uniform_newly_available=sum(r["uniform_correct"] for r in missing),
        mean_added_boxes=float(np.mean([r["added"] for r in rows])) if rows else None)
    return summary


def main():
    if (HERE/"evaluation-frozen.json").exists():
        raise RuntimeError("Evaluation already complete")
    pred_lock=read(HERE/"predictions-frozen.json")
    rank_lock=read(HERE/"ranking-frozen.json")
    assert digest(HERE/"score.py")==rank_lock["files"]["score.py"]
    assert digest(MODEL/"frozen.json")==pred_lock["frozen_model"]==rank_lock["models"]["v52"]
    assert digest(HERE/"ranking-frozen.json")==pred_lock["ranking"]
    assert digest(HERE/"predictions.json")==pred_lock["predictions"]
    sys.path.insert(0,str(RESEARCH/"resources_v42"))
    import runtime
    import trimesh
    plan=read(HERE/"protocol.json")
    tree=read(RESEARCH/"external_v18/source/PIXIE-dataset-tree.json")
    assert plan["commit"]==tree["sha"]
    blobs={r["path"]:r["sha"] for r in tree["tree"]}
    old_by_id=dict(zip((r["id"] for r in read(PRIOR/"predictions.json")["rows"]), read(PRIOR/"answers-used.json"), strict=True))
    old_by_score={r["id"]:r for r in read(PRIOR/"comparison.json")["rows"]}
    meshes={}
    measured=[]
    evidence=[]
    (HERE/"answers").mkdir(exist_ok=True)
    for row in read(HERE/"predictions.json")["rows"]:
        case_id,key=row["id"],row["model"]
        source=str(PurePosixPath(row["source"].removeprefix("public/pixie/").replace("/data/","/gt/")).with_suffix(".json"))
        if case_id in old_by_id:
            old=old_by_id[case_id]
            path=RESEARCH/old["path"]
            assert digest(path)==old["sha256"]
        else:
            path=HERE/"answers"/(case_id+".json")
            if not path.exists():
                path.write_bytes(public_blob(plan["commit"],source,blobs[source],200000))
        raw=path.read_bytes()
        assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blobs[source]
        evidence.append(dict(id=case_id,source=source,sha256=digest(path)))
        if key not in meshes:
            mesh=trimesh.load(RESEARCH/f"external_v18/public/pixie/dataset/{key}/{key}.obj",force="mesh",process=False)
            vertices=np.asarray(mesh.vertices)
            meshes[key]=vertices[::max(1,len(vertices)//2500)]
        truth,R,t=rectangle_cad(meshes[key],read(path),np.array(row["intrinsic"]))
        boxes=row["candidates"]
        n=row["original_count"]
        valid=np.asarray([overlap(b,truth)>=.5 for b in boxes],dtype=bool)
        methods={}
        for name,method in row["methods"].items():
            labels=valid if name=="v52" else valid[:n]
            scores=np.asarray(method["scores"])
            assert len(scores)==len(labels)
            i=method["index"]
            result="held" if i is None else ("correct" if labels[i] else "wrong")
            pose=method.get("pose")
            success=False
            if pose is not None:
                pose=np.asarray(pose)
                rotation=np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3]@R.T)-1)/2,-1,1)))
                translation=np.linalg.norm(pose[:3,3]-t)/row["diameter"]
                success=bool(rotation<=10 and translation<=.1)
            top_correct=bool(len(labels) and labels[int(scores.argmax())])
            methods[name]=dict(result=result,available=bool(labels.any()),top_correct=top_correct,
                pose_success=success,within_auc=pair_auroc(scores,labels))
            if case_id in old_by_score and name in ("v50","v51"):
                old=old_by_score[case_id][name]
                assert top_correct==(old["top_iou"]>=.5) and success==old["pose_success"]
                assert result==("held" if old["abstained"] else ("correct" if old["iou"]>=.5 else "wrong"))
        with Image.open(RESEARCH/row["image"]) as image:
            grid=uniform_controls(len(valid)-n,*image.size)
            uniform=any(overlap(b,truth)>=.5 for b in grid)
        measured.append(dict(id=case_id,scope=row["scope"],methods=methods,original=n,added=len(valid)-n,
                             uniform_correct=uniform,exif_orientation=row["exif_orientation"]))
    groups={s:[r for r in measured if r["scope"]==s] for s in ("previous112","previous8","fresh14")}
    groups["regression120"]=groups["previous112"]+groups["previous8"]
    results={k:metrics(v) for k,v in groups.items()}
    write(HERE/"comparison.json",dict(summary=results,rows=measured,annotations=evidence,
        original_box_ablation="v52 rescored original proposals only. No expanded-proposal features or pose.",
        uniform_control="One fixed Halton window sequence. Diagnostic of matched proposal count, not an optimized detector.",
        pose_success="rotation <= 10 degrees and translation <= 0.1 diameters",assembly_error_measured=False))
    write(HERE/"evaluation-frozen.json",dict(comparison=digest(HERE/"comparison.json"),
        predictions=digest(HERE/"predictions-frozen.json"),source=digest(HERE/"score.py")))
    for scope in ("regression120","fresh14"):
        print(scope,{k:[v["available"],v["raw_top_correct"],v["correct"],v["wrong"],v["pose_success"]]
                     for k,v in results[scope].items() if "pose_success" in v})


if __name__=="__main__":
    main()
