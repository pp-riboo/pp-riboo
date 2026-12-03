"""Apply unchanged MegaPose only to accepted detections, before any scoring."""
import multiprocessing
import sys
import numpy as np
from PIL import Image
from protocol import HERE, PRIOR, RESEARCH, MODEL, read, write, digest


def main():
    if (HERE/"predictions-frozen.json").exists():
        raise RuntimeError("3D predictions already frozen")
    lock=read(HERE/"ranking-frozen.json")
    for name,sha in lock["files"].items():
        assert digest(HERE/name)==sha
    assets=read(RESEARCH/"target_v50_eval/inference-inputs.json")["files"]
    for path,sha in assets.items():
        assert digest(RESEARCH/path)==sha
    prior={r["id"]:r for r in read(PRIOR/"predictions.json")["rows"]}
    assert digest(PRIOR/"predictions.json")==read(HERE/"protocol.json")["regression_predictions"]
    rows=read(HERE/"ranking.json")["rows"]
    sys.path.insert(0,str(RESEARCH/"resources_v42"))
    import runtime
    import torch
    import pandas as pd
    from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
    from megapose.inference.utils import load_pose_models
    from megapose.inference.pose_estimator import PoseEstimator
    from megapose.inference.types import ObservationTensor
    from megapose.utils.tensor_collection import PandasTensorCollection
    objects=RigidObjectDataset([RigidObject(key,RESEARCH/f"external_v18/public/pixie/dataset/{key}/{key}.obj",mesh_units="m") for key in sorted({r["model"] for r in rows})])
    coarse,refiner,_=load_pose_models("coarse-rgb-906902141","refiner-rgb-653307694",objects,True,
        dict(n_workers=1,preload_cache=False),RESEARCH/"resources_v42/models")
    estimator=PoseEstimator(refiner,coarse,bsz_images=16).cuda().eval()
    reused=inferred=0
    try:
        for row in rows:
            cache={}
            old=prior.get(row["id"])
            if old:
                assert old["image_sha256"]==row["image_sha256"] and old["intrinsic"]==row["intrinsic"] and old["model"]==row["model"]
                for name in ("v49","v50","v51"):
                    if old[name+"_pose"] is not None:
                        cache[tuple(old[name+"_bbox"])]=old[name+"_pose"]
            for name in ("v50","v51","v52"):
                method=row["methods"][name]
                index=method["index"]
                pose=None
                if index is not None:
                    box=tuple(row["candidates"][index])
                    if box in cache:
                        pose=cache[box]
                        reused+=1
                    else:
                        with Image.open(RESEARCH/row["image"]) as frame:
                            rgb=np.array(frame.convert("RGB"))
                        obs=ObservationTensor.from_numpy(rgb,None,np.array(row["intrinsic"])).cuda()
                        info=pd.DataFrame([dict(label=row["model"],batch_im_id=0,instance_id=0,score=1.)])
                        det=PandasTensorCollection(infos=info,bboxes=torch.tensor([box],dtype=torch.float32)).cuda()
                        pred,_=estimator.run_inference_pipeline(obs,det,n_refiner_iterations=5,n_pose_hypotheses=1)
                        pose=pred.poses[0].cpu().tolist()
                        assert np.isfinite(pose).all()
                        cache[box]=pose
                        inferred+=1
                method["pose"]=pose
    finally:
        estimator.coarse_model.renderer.stop()
    write(HERE/"predictions.json",dict(rows=rows))
    write(HERE/"predictions-frozen.json",dict(ranking=digest(HERE/"ranking-frozen.json"),
        predictions=digest(HERE/"predictions.json"),frozen_model=digest(MODEL/"frozen.json"),
        inferred=inferred,reused=reused,answers_read=False))
    print("Pose predictions fixed",dict(inferred=inferred,reused=reused))


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
