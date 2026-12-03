"""Score only frozen predictions using pinned PIXIE pose annotations and CAD."""
import hashlib
import urllib.request
import sys
import numpy as np
from shared_eval import ROOT, PREVIOUS, MODEL, RESEARCH, read, write, digest

METHODS=("v49","v50","v50_control","v51")


def overlap(box, truth):
    if box is None:
        return 0.
    box=np.asarray(box)
    intersection=np.maximum(0.,np.minimum(box[2:],truth[2:])-np.maximum(box[:2],truth[:2])).prod()
    union=np.prod(box[2:]-box[:2])+np.prod(truth[2:]-truth[:2])-intersection
    return float(intersection/max(float(union),1.e-10))


def average_precision(scores, correct):
    """Integrate precision over recall with equal scores evaluated jointly."""
    scores=np.asarray(scores)
    correct=np.asarray(correct,dtype=bool)
    if not correct.any():
        return None
    total=0.
    for val in np.unique(scores):
        group=scores==val
        above=scores>=val
        total+=float(correct[group].sum()*correct[above].mean())
    return total/int(correct.sum())


def pair_auroc(scores, correct):
    positive=np.asarray(scores)[correct]
    negative=np.asarray(scores)[~np.asarray(correct,dtype=bool)]
    if not len(positive) or not len(negative):return None
    dif=positive[:,None]-negative[None,:]
    return float(np.mean((dif>0)+.5*(dif==0)))


def low_false_positive_area(scores, correct, cap=.05):
    """Mean true-positive rate on FPR 0..cap, grouping ties; outputs no threshold."""
    positives=int(correct.sum())
    negatives=len(correct)-positives
    if not positives or not negatives:
        return None
    recall=false_rate=area=0.
    for val in sorted(set(scores),reverse=True):
        group=scores==val
        next_recall=recall+float((correct&group).sum())/positives
        next_rate=false_rate+float((~correct&group).sum())/negatives
        if next_rate>cap:
            partial=recall+(next_recall-recall)*(cap-false_rate)/(next_rate-false_rate)
            area+=(cap-false_rate)*(partial+recall)/2
            break
        area+=(next_rate-false_rate)*(next_recall+recall)/2
        recall,false_rate=next_recall,next_rate
    return area/cap


def summary(rows):
    if not rows:
        return {}
    result={}
    for method in METHODS:
        metrics=[r[method] for r in rows]
        correct=np.array([m["top_iou"]>=.5 for m in metrics],bool)
        scores=np.array([m["max_score"] for m in metrics])
        result[method]=dict(count=len(rows),correct=sum(m["iou"]>=.5 for m in metrics),
            wrong_accepted=sum(not m["abstained"] and m["iou"]<.5 for m in metrics),abstained=sum(m["abstained"] for m in metrics),
            pose_success=sum(m["pose_success"] for m in metrics),pixel_success=sum(m["pixel_success"] for m in metrics),
            top_correct=int(correct.sum()),correct_top_rejected=sum(m["top_iou"]>=.5 and m["abstained"] for m in metrics),
            mean_iou=float(np.mean([m["iou"] for m in metrics])),
            top_correct_ap=average_precision(scores,correct),top_correct_auroc=pair_auroc(scores,correct),
            top_correct_mean_tpr_at_fpr_0_to_05=low_false_positive_area(scores,correct),
            score_median_top_correct=float(np.median(scores[correct])) if correct.any() else None,
            score_median_top_wrong=float(np.median(scores[~correct])) if (~correct).any() else None)
    result["good_proposal_available"]=sum(r["best_iou"]>=.5 for r in rows)
    return result


def score_same_candidates(cases, measurements):
    """Across models, use exactly the same candidates and correctness labels."""
    groups=[(cases[row["id"]],row["candidate_correct"]) for row in measurements]
    if not groups:
        return {}
    labels=np.asarray([value for _,values in groups for value in values],dtype=bool)
    result=dict(positive=int(labels.sum()),negative=int((~labels).sum()))
    for method in METHODS:
        scores=np.asarray([v for case,_ in groups for v in case[method+"_scores"]])
        pair_scores=[pair_auroc(case[method+"_scores"],np.array(values,dtype=bool))
                     for case,values in groups if any(values) and not all(values)]
        result[method]=dict(pooled_ap=average_precision(scores,labels),
            pooled_auroc=pair_auroc(scores,labels),
            scene_mean_pairwise_auroc=float(np.mean(pair_scores)) if pair_scores else None,
            mixed_scenes=len(pair_scores))
    return result


def main():
    assert not (ROOT/"evaluation-frozen.json").exists()
    lock=read(ROOT/"predictions-frozen.json")
    for name,value in lock["files"].items():
        assert digest(ROOT/name)==value
    assert digest(MODEL/"frozen.json")==lock["models"]["v51"]
    import cv2
    sys.path.insert(0,str(RESEARCH/"resources_v42"))
    import runtime
    import trimesh
    from pathlib import PurePosixPath
    tree=read(RESEARCH/"external_v18/source/PIXIE-dataset-tree.json")
    official={r["path"]:r.get("sha") for r in tree["tree"]}
    previous={r["id"]:r for r in read(PREVIOUS/"answers-used.json")}
    answerdir=ROOT/"answers"
    answerdir.mkdir(exist_ok=True)
    rows=[]
    meshes={}
    answer_manifest=[]
    cases={r["id"]:r for r in read(ROOT/"predictions.json")["rows"]}
    for case in cases.values():
        key=case["model"]
        source=case["source"].removeprefix("public/pixie/").replace("/data/","/gt/")
        name=str(PurePosixPath(source).with_suffix(".json"))
        if case["id"] in previous:
            a=previous[case["id"]]
            assert a["source"]==name
            path=RESEARCH/a["local_path"]
            assert digest(path)==a["sha256"]
        else:
            path=answerdir/(case["id"]+".json")
            if not path.is_file():
                with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{name}',timeout=45) as response:
                    data=response.read(200000)
                assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==official[name]
                path.write_bytes(data)
        data=path.read_bytes()
        assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==official[name]
        answer_manifest.append(dict(path=path.relative_to(RESEARCH).as_posix(),sha256=digest(path)))
        gt=read(path)
        if key not in meshes:
            vertices=np.asarray(trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{key}/{key}.obj',force="mesh",process=False).vertices)
            meshes[key]=vertices[::max(1,len(vertices)//2500)]
        vertices=meshes[key]
        K=np.array(case["intrinsic"])
        def project(rotation,translation):
            camera=vertices@rotation.T+translation
            points=camera@K.T
            return points[:,:2]/points[:,2:],camera[:,2]>0
        gt_rotation=cv2.Rodrigues(np.array(gt["rvec"]))[0]
        gt_t=np.array(gt["tvec"])
        gt_pixels,valid=project(gt_rotation,gt_t)
        truth=np.r_[gt_pixels[valid].min(0),gt_pixels[valid].max(0)]
        boxes=case["candidates"]
        row={k:case[k] for k in ("id","scope","model","exif_orientation")}
        qualities=[overlap(b,truth) for b in boxes]
        row["candidate_correct"]=[q>=.5 for q in qualities]
        row["best_iou"]=max(qualities,default=0.)
        for method in METHODS:
            scores=case[method+"_scores"]
            assert len(scores)==len(boxes)
            top=int(np.argmax(scores)) if scores else None
            box,pose=case[method+"_bbox"],case[method+"_pose"]
            m=dict(abstained=box is None,iou=overlap(box,truth),
                   top_iou=overlap(None if top is None else boxes[top],truth),max_score=max(scores,default=0.),
                   pose_success=False,pixel_success=False)
            if pose is not None:
                pose=np.array(pose)
                angle=float(np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3]@gt_rotation.T)-1)/2,-1,1))))
                offset=float(np.linalg.norm(pose[:3,3]-gt_t)/case["diameter"])
                pixels,visible=project(pose[:3,:3],pose[:3,3])
                err=float(np.linalg.norm(pixels-gt_pixels,axis=1).mean()) if (visible & valid).all() else None
                m.update(rotation=angle,translation=offset,pose_success=angle<=10 and offset<=.1,
                         pixel_success=err is not None and err<=5)
            row[method]=m
        rows.append(row)
    subsets={scope:[r for r in rows if r["scope"]==scope] for scope in ("previous112","fresh")}
    subsets.update(previous_unchanged110=[r for r in subsets["previous112"] if r["exif_orientation"] in [1,None]],
                   fresh_unchanged=[r for r in subsets["fresh"] if r["exif_orientation"] in [1,None]],
                   fresh_changed=[r for r in subsets["fresh"] if r["exif_orientation"] not in [1,None]])
    assert len(subsets["previous_unchanged110"])==110
    results={scope:summary(group) for scope,group in subsets.items()}
    candidate_results={scope:score_same_candidates(cases,group) for scope,group in subsets.items()}
    reference=read(PREVIOUS/"comparison.json")["summary"]["all112"]
    for method in ("v49","v50"):
        for metric in ("correct","wrong_accepted","abstained","pose_success","top_correct","pixel_success"):
            assert results["previous112"][method][metric]==reference[method][metric]
    write(ROOT/"answers-used.json",answer_manifest)
    write(ROOT/"comparison.json",dict(summary=results,same_candidates=candidate_results,rows=rows,thresholds_unchanged_after_test=True,
          v50_control="same v50 scores and candidate rank, only the decision threshold calibrated on v51 development data",
          score_discrimination="AP and pairwise AUROC predict whether this method's own raw top box is correct. Different methods can have different targets/prevalence. v49 raw scores exclude its final fallback.",
          pose_success_definition="rotation<=10deg and translation/object diameter<=0.1",assembly_error_accuracy_measured=False,
          new_products=False,new_source=False,app_applied=False))
    write(ROOT/"evaluation-frozen.json",dict(files={n:digest(ROOT/n) for n in ["comparison.json","answers-used.json","predictions-frozen.json","score51.py"]}))
    for scope in ("previous112","fresh"):
        print(scope,{m:[results[scope][m][k] for k in ("correct","wrong_accepted","abstained","top_correct","pose_success","top_correct_auroc")] for m in METHODS} if results[scope] else {})


if __name__=="__main__":
    main()
