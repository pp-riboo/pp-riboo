"""Run frozen candidate ranking and pose estimation without evaluation labels."""
import argparse
import hashlib
import io
import multiprocessing
import sys
import urllib.request
from shared_eval import ROOT, PREVIOUS, MODEL, RESEARCH, read, write, digest


def fresh_images(selection):
    import cv2
    import numpy as np
    from PIL import Image
    directory = ROOT / "images"
    directory.mkdir(exist_ok=True)
    result = []
    for item in selection["cases"]:
        path = directory / (item["id"] + ".png")
        manifest = path.with_suffix(".json")
        if manifest.is_file():
            row = read(manifest)
            assert row["blob_sha"] == item["blob_sha"] and digest(path) == row["image_sha256"]
        else:
            url = f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{selection["commit"]}/{item["source"]}'
            with urllib.request.urlopen(url, timeout=45) as response:
                data = response.read(item["size"] + 1)
            assert len(data) == item["size"]
            check = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data)
            assert check.hexdigest() == item["blob_sha"]
            with Image.open(io.BytesIO(data)) as image:
                orientation = image.getexif().get(274)
                rgb = np.array(image.convert("RGB"))
            height, width = rgb.shape[:2]
            calibration = read(RESEARCH / f'resources_v42/sources/{item["model"]}-calibration.json')
            intrinsics = np.array(calibration["intrinsics_mtx"], dtype=float)
            pixels = cv2.undistort(rgb, intrinsics, np.array(calibration["dist_coeffs"]))
            size = tuple(round(n * 640 / max(height, width)) for n in (width, height))
            intrinsics[0] *= size[0] / width
            intrinsics[1] *= size[1] / height
            Image.fromarray(cv2.resize(pixels, size)).save(path)
            with Image.open(path) as clean:
                assert not clean.getexif()
            row = dict(item, image=path.relative_to(RESEARCH).as_posix(), image_sha256=digest(path),
                       exif_orientation=orientation, intrinsic=intrinsics.tolist(), scope="fresh")
            write(manifest, row)
        result.append(row)
    write(ROOT / "acquisition.json", dict(rows=result,metadata_removed=True,answers_read=False))
    return result


def estimate_poses(rows, old, restored_pose_assets):
    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(0, str(RESEARCH / "resources_v42"))
    import runtime
    import pandas as pd
    from megapose.datasets.object_dataset import RigidObject, RigidObjectDataset
    from megapose.inference.utils import load_pose_models
    from megapose.inference.pose_estimator import PoseEstimator
    from megapose.inference.types import ObservationTensor
    from megapose.utils.tensor_collection import PandasTensorCollection
    assert restored_pose_assets
    objects = RigidObjectDataset([RigidObject(key, RESEARCH / f'external_v18/public/pixie/dataset/{key}/{key}.obj',
                                              mesh_units="m") for key in sorted({r["model"] for r in rows})])
    coarse, refiner, _ = load_pose_models("coarse-rgb-906902141", "refiner-rgb-653307694", objects,
        True, dict(n_workers=1, preload_cache=False), RESEARCH/"resources_v42/models")
    estimator = PoseEstimator(refiner, coarse, bsz_images=16).cuda().eval()
    counts = dict(reused=0,inferred=0)
    try:
        for row in rows:
            prior = old.get(row["id"])
            cache = {}
            if prior is not None:
                assert prior["image_sha256"] == row["image_sha256"] and prior["intrinsic"] == row["intrinsic"]
                assert prior["model"] == row["model"]
                for version in ("v47","v49","v50"):
                    if prior[version+"_pose"] is not None:
                        cache[tuple(prior[version+"_bbox"])] = prior[version+"_pose"]
            for version in ("v49","v50","v50_control","v51"):
                box = row[version+"_bbox"]
                if box is None:
                    matrix = None
                elif tuple(box) in cache:
                    counts["reused"] += 1
                    matrix = cache[tuple(box)]
                else:
                    rgb = np.array(Image.open(RESEARCH / row["image"]).convert("RGB"))
                    observation = ObservationTensor.from_numpy(rgb, None, np.array(row["intrinsic"])).cuda()
                    detections = PandasTensorCollection(infos=pd.DataFrame([dict(label=row["model"],batch_im_id=0,instance_id=0,score=1.)]),
                        bboxes=torch.tensor([box],dtype=torch.float32)).cuda()
                    pred,_ = estimator.run_inference_pipeline(observation,detections,n_refiner_iterations=5,n_pose_hypotheses=1)
                    matrix = pred.poses[0].cpu().tolist()
                    assert np.isfinite(matrix).all()
                    cache[tuple(box)] = matrix
                    counts["inferred"] += 1
                row[version+"_pose"] = matrix
    finally:
        estimator.coarse_model.renderer.stop()
    return counts


def main(offline_only=False):
    assert not (ROOT/"predictions-frozen.json").exists()
    source = {name:digest(ROOT/name) for name in ("shared_eval.py","infer51.py","score51.py","selection-frozen.json")}
    lock = read(MODEL/"frozen.json")
    selection = read(ROOT/"evaluation-selection.json")
    assert digest(ROOT/"evaluation-selection.json") == read(ROOT/"selection-frozen.json")["selection_sha256"]
    if "evaluation_selection_sha256" in lock:
        assert lock["evaluation_selection_sha256"] == source["selection-frozen.json"]
    prior_lock = read(PREVIOUS/"predictions-frozen.json")
    for name, value in prior_lock["files"].items():
        assert digest(PREVIOUS/name) == value
    model_locks = {v:digest(RESEARCH/f) for v,f in [("v49","proposals_v49_native/frozen.json"),
                       ("v50","target_v50_calibrated/frozen.json"),("v51","real_v51/frozen.json")]}
    assert model_locks["v49"] == prior_lock["reference_freeze_sha256"]
    assert model_locks["v50"] == prior_lock["model_freeze_sha256"]
    write(ROOT/"inference-lock.json",dict(source=source,models=model_locks,old_predictions_sha256=digest(PREVIOUS/"predictions.json"),
          scope="regression_only" if offline_only else "regression_and_preselected_fresh",answers_read=False))
    sys.path.insert(0,str(RESEARCH/"proposals_v49_native"))
    import runtime49
    sys.path.insert(0,str(MODEL))
    import runtime51
    import torch
    import cv2
    import numpy as np
    from PIL import Image

    old = {r["id"]:r for r in read(PREVIOUS/"predictions.json")["rows"]}
    assert len(old)==112
    pose_assets = read(PREVIOUS/"inference-inputs.json")["files"]
    for relative, value in pose_assets.items():
        assert digest(RESEARCH/relative) == value
    orientation = {r["id"]:r["exif_orientation"] for r in read(RESEARCH/"target_v50_oriented_eval/acquisition.json")["rows"]}
    cases = [dict(row,scope="previous112",exif_orientation=orientation[row["id"]]) for row in old.values()]
    if not offline_only:
        geometry = {r["model"]:{k:r[k] for k in ("center","diameter")} for r in old.values()}
        cases.extend(dict(r,**geometry[r["model"]]) for r in fresh_images(selection))
    runtime49.setup(5101)
    ref = runtime49.ProposalMatcher49()
    # Isolate new model-independent SAM caches without editing previous experiment folders.
    ref.generator.generate.__globals__["HERE"] = ROOT
    model = runtime51.ProposalMatcher51()
    for key in sorted({r["model"] for r in cases}):
        paths = [RESEARCH/f"resources_v42/cache/{key}/templates/{i:03d}-0.png" for i in range(72)]
        ref.bank(key,paths)
        model.bank(key,paths)
    actual_gate = read(RESEARCH/"target_v50_calibrated/frozen.json")["policy"]["gate"]
    control_gate = lock["policy"]["v50_control_gate"]
    def index(scores, gate):
        if not scores:
            return None
        best = int(np.argmax(scores))
        return best if scores[best] >= gate else None
    rows=[]
    max_diffs = dict(v49=0.,v50=0.)
    for case in cases:
        image_path = RESEARCH/case["image"]
        assert digest(image_path) == case["image_sha256"]
        rgb = np.array(Image.open(image_path).convert("RGB"))
        h,w = rgb.shape[:2]
        small = cv2.resize(rgb,(256,256))
        prob=ref.regions.probabilities(torch.from_numpy(small.copy()).permute(2,0,1)[None])[0]
        base=ref.regions.proposals(small,prob,.5)
        previous=ref.analyze(rgb,base,prob,case["model"])
        proposals=previous["proposals"]
        out=model.analyze_proposals(rgb,proposals,prob,case["model"])
        # All three consume the same ordered boxes. V49 accepted may differ from its context score argmax.
        boxes=[(np.asarray(p["box"])*np.array([w,h,w,h])/256).tolist() for p in proposals]
        scores={k:np.asarray(v,dtype=float).tolist() for k,v in [("v49",previous["scores"]),("v50",out["v50_scores"]),("v51",out["scores"])]}
        assert all(len(v)==len(boxes)<=60 and np.isfinite(v).all() for v in scores.values())
        scores["v50_control"]=scores["v50"]
        choices=dict(v49=previous["index"],v50=index(scores["v50"],actual_gate),v50_control=index(scores["v50"],control_gate),v51=out["index"])
        assert choices["v51"] == index(scores["v51"],lock["policy"]["gate"])
        if case["scope"]=="previous112":
            assert np.array_equal(boxes,case["candidates"])
            for method in ("v49","v50"):
                difference=float(np.max(np.abs(np.array(scores[method])-case[method+"_scores"]))) if boxes else 0.
                max_diffs[method]=max(max_diffs[method],difference)
                assert difference < 1e-4 and choices[method]==case[method+"_index"], (case["id"],method,difference)
        row={k:case[k] for k in ("id","image","image_sha256","source","scope","model","intrinsic","center","diameter","exif_orientation")}
        row["candidates"]=boxes
        for method in choices:
            chosen=choices[method]
            row.update({method+"_index":chosen,method+"_scores":scores[method],method+"_bbox":None if chosen is None else boxes[chosen]})
        rows.append(row)
        if len(rows)%16==0:print("v51 scored",len(rows),"/",len(cases),flush=True)
    del ref,model
    torch.cuda.empty_cache()
    write(ROOT/"rank-predictions.json",rows)
    pose_counts=estimate_poses(rows,old,pose_assets)
    write(ROOT/"predictions.json",dict(rows=rows))
    assert digest(MODEL/"frozen.json") == model_locks["v51"]
    write(ROOT/"predictions-frozen.json",dict(files={n:digest(ROOT/n) for n in ["predictions.json","rank-predictions.json","inference-lock.json","infer51.py","score51.py","shared_eval.py","evaluation-selection.json"]},models=model_locks,
          reproduced_baselines=112,maximum_score_difference=max_diffs,pose_counts=pose_counts,answers_read=False))
    print("Frozen",len(rows),max_diffs,pose_counts,flush=True)


if __name__=="__main__":
    multiprocessing.freeze_support()
    parser=argparse.ArgumentParser()
    parser.add_argument("--offline-only",action="store_true")
    main(parser.parse_args().offline_only)
