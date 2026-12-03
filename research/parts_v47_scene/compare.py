"""Frozen-policy v47 replacement regression on the existing 64 PIXIE frames.

No evaluation answers are imported here. Existing matching boxes may reuse the
same MegaPose outputs; every uncached accepted box is inferred with the same
official RGB models and refinement settings. This is not a new independent test.
"""
from pathlib import Path
import sys,importlib.util,time,multiprocessing
EVALROOT=Path(__file__).resolve().parent
RESEARCH=EVALROOT.parent
sys.path.insert(0,str(RESEARCH/'vision_v46_eval'))
import runtime46 as old
from runtime46 import torch,np,cv2,Image,read,write,sha,setup,tensor
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime
import pandas as pd
from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
from megapose.inference.utils import load_pose_models
from megapose.inference.pose_estimator import PoseEstimator
from megapose.inference.types import ObservationTensor
from megapose.utils.tensor_collection import PandasTensorCollection

def main():
 setup(4701);assert not(EVALROOT/'predictions-frozen.json').exists();started=time.monotonic()
 parent=RESEARCH/'vision_v46_eval';new=RESEARCH/'parts_v47_train'
 parent_lock=read(parent/'predictions-frozen.json')
 for name,digest in parent_lock['files'].items():assert sha(parent/name)==digest
 parent_policy=read(parent/'frozen.json')['policies']['finetuned'];new_lock=read(new/'frozen.json')
 assert sha(new/'model.pt')==new_lock['model_sha256'];assert sha(RESEARCH/'vision_v46/model.pt')==new_lock['parent_sha256']
 for name,digest in new_lock['sources'].items():assert sha(new/name)==digest
 policy=dict(aggregation=parent_policy['aggregation'],gate=parent_policy['gate']);assert policy==dict(aggregation='top3',gate=0.5030017197132111)
 protocol=dict(task='existing64 fixed-policy v47 replacement regression',new_independent_test=False,training=False,policy=policy,policy_recalibrated=False,parent_predictions_sha256=sha(parent/'predictions.json'),parent_freeze_sha256=sha(parent/'frozen.json'),new_freeze_sha256=sha(new/'frozen.json'),new_model_sha256=sha(new/'model.pt'),runtime_source_sha256=sha(parent/'runtime46.py'),script_sha256=sha(Path(__file__)),megapose='official RGB coarse/refiner; 1 hypothesis; 5 refinements; calibrated RGB long edge640; same CAD',app_applied=False,answers_read=False)
 write(EVALROOT/'protocol.json',protocol)
 rows=read(parent/'predictions.json')['rows'];assert len(rows)==64
 matcher=old.CorrectedMatching();student=matcher.encoders['finetuned'];student.load_state_dict(torch.load(new/'model.pt',weights_only=True,map_location='cpu')['state']);student.eval();matcher.encoders={'finetuned':student};matcher.banks={'finetuned':{}}
 keys=sorted({r['model'] for r in rows})
 for key in keys:matcher.bank(key,[RESEARCH/'resources_v42/cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)])
 ds=RigidObjectDataset([RigidObject(key,RESEARCH/f'external_v18/public/pixie/dataset/{key}/{key}.obj',mesh_units='m') for key in keys]);coarse,refiner,_=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),RESEARCH/'resources_v42/models');pose=PoseEstimator(refiner,coarse,bsz_images=16).cuda().eval();results=[];reused=0;inferred=0
 try:
  for row in rows:
   image=np.array(Image.open(RESEARCH/row['image']).convert('RGB'));h,w=image.shape[:2];small=cv2.resize(image,(256,256));prob=matcher.regions.probabilities(tensor(small)[None])[0];props=matcher.regions.proposals(small,prob,.5);scale=np.array([w,h,w,h])/256;boxes=[(np.array(p['box'])*scale).tolist() for p in props]
   assert len(boxes)==len(row['candidates'])
   for a,b in zip(boxes,row['candidates']):assert np.allclose(a,b,rtol=0,atol=1e-6)
   sims=matcher.scores(image,props,row['model'])['finetuned'];index,scores=old.choose(sims,policy);box=None if index is None else boxes[index];prediction=None;cache_method=None;seconds=0.
   if box is not None:
    for method in ['finetuned','corrected_parent','v44']:
     cached_box=row[method+'_bbox'];cached_pose=row[method+'_pose']
     if cached_box is not None and cached_pose is not None and np.allclose(box,cached_box,rtol=0,atol=1e-6):
      assert np.isfinite(np.array(cached_pose)).all();prediction=cached_pose;cache_method=method;reused+=1;break
    if prediction is None:
     detections=PandasTensorCollection(infos=pd.DataFrame([dict(label=row['model'],batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([box],dtype=torch.float32)).cuda();obs=ObservationTensor.from_numpy(image,None,np.array(row['intrinsic'])).cuda();start=time.monotonic();p,_=pose.run_inference_pipeline(obs,detections,n_refiner_iterations=5,n_pose_hypotheses=1);prediction=p.poses[0].cpu().tolist();seconds=time.monotonic()-start;inferred+=1
   result={k:row[k] for k in ['id','model','scope','source','image','intrinsic','center','diameter']};result.update(v46_bbox=row['finetuned_bbox'],v46_pose=row['finetuned_pose'],v46_scores=row['finetuned_scores'],v47_bbox=box,v47_pose=prediction,v47_scores=scores,candidates=boxes,candidates_reproduced=True,pose_reused_from=cache_method,new_pose_seconds=seconds,can_advance=False);results.append(result);write(EVALROOT/'predictions.json',dict(rows=results));print('v47 fixed regression',len(results),row['id'],'accepted',box is not None,'cached',cache_method,flush=True)
 finally:pose.coarse_model.renderer.stop()
 write(EVALROOT/'inference-summary.json',dict(count=len(results),candidate_reproduction_count=len(results),cached_pose_count=reused,new_pose_inferences=inferred,elapsed_seconds=time.monotonic()-started,policy_recalibrated=False,answers_read=False,app_applied=False))
 write(EVALROOT/'predictions-frozen.json',dict(files={p:sha(EVALROOT/p) for p in ['protocol.json','predictions.json','inference-summary.json','compare.py']},answers_read=False,new_independent_test=False,app_applied=False))
if __name__=='__main__':
 try:main()
 finally:
  for child in multiprocessing.active_children():child.terminate();child.join(timeout=5)
