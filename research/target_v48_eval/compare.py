"""Post-freeze v47/v48 same-candidate RGB pose comparison; no answer access."""
from pathlib import Path
import sys,hashlib,json,time,multiprocessing
EVALROOT=Path(__file__).resolve().parent;RESEARCH=EVALROOT.parent

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 assert not(EVALROOT/'predictions-frozen.json').exists()
 candidate=RESEARCH/'target_v48';assert (candidate/'frozen.json').exists()
 lock=read(candidate/'frozen.json');selection_lock=read(EVALROOT/'selection-frozen.json')
 assert sha(EVALROOT/'evaluation-selection.json')==selection_lock['selection_sha256']
 policyroot=RESEARCH/'target_v48_policy';policyhash=sha(policyroot/'frozen.json');policyfreeze=read(policyroot/'frozen.json');assert policyfreeze['train_freeze_sha256']==sha(candidate/'frozen.json');assert policyfreeze['selection_freeze_sha256']==sha(EVALROOT/'selection-frozen.json');policy=policyfreeze['policy']
 for item in policyfreeze['models']:assert sha(RESEARCH/item['path'])==item['sha256']
 for name,digest in policyfreeze['sources'].items():assert sha(policyroot/name)==digest
 oldroot=RESEARCH/'parts_v47_scene';oldfreeze=read(oldroot/'predictions-frozen.json')
 for name,digest in oldfreeze['files'].items():assert sha(oldroot/name)==digest
 write(EVALROOT/'inference-lock.json',dict(model_freeze_sha256=sha(candidate/'frozen.json'),policy_freeze_sha256=policyhash,policy=policy,selection_freeze_sha256=sha(EVALROOT/'selection-frozen.json'),old_predictions_sha256=sha(oldroot/'predictions.json'),script_sha256=sha(Path(__file__)),policy_changed_using_test=False,answers_read=False,app_applied=False))
 # Imports and GPU allocation occur only after both freezes above are checked.
 sys.path.insert(0,str(candidate));import runtime48
 import torch,numpy as np,cv2
 from PIL import Image
 sys.path.insert(0,str(RESEARCH/'resources_v42'));import runtime
 import pandas as pd
 from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
 from megapose.inference.utils import load_pose_models
 from megapose.inference.pose_estimator import PoseEstimator
 from megapose.inference.types import ObservationTensor
 from megapose.utils.tensor_collection import PandasTensorCollection
 from acquire import acquire
 runtime48.setup(4801);started=time.monotonic();old=read(oldroot/'predictions.json')['rows'];assert len(old)==64
 geometry={r['model']:{k:r[k] for k in ['center','diameter']} for r in old}
 fresh=acquire(candidate/'frozen.json',policyroot/'frozen.json');cases=[dict(r,scope='previous64') for r in old]+[dict(r,**geometry[r['model']]) for r in fresh]
 model=runtime48.TargetRegions48(load_head=True);keys=sorted(geometry)
 for key in keys:model.bank(key,[RESEARCH/'resources_v42/cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)])
 ds=RigidObjectDataset([RigidObject(key,RESEARCH/f'external_v18/public/pixie/dataset/{key}/{key}.obj',mesh_units='m') for key in keys]);coarse,refiner,_=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),RESEARCH/'resources_v42/models');pose=PoseEstimator(refiner,coarse,bsz_images=16).cuda().eval()
 results=[];reused=0;inferred=0;reproduced=0;max_cosine_difference=0.
 def estimate(image,K,key,box):
  detections=PandasTensorCollection(infos=pd.DataFrame([dict(label=key,batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([box],dtype=torch.float32)).cuda();observation=ObservationTensor.from_numpy(image,None,K).cuda();prediction,_=pose.run_inference_pipeline(observation,detections,n_refiner_iterations=5,n_pose_hypotheses=1);matrix=prediction.poses[0].cpu().tolist();assert np.isfinite(matrix).all();return matrix
 try:
  for row in cases:
   assert sha(policyroot/'frozen.json')==policyhash
   image=np.array(Image.open(RESEARCH/row['image']).convert('RGB'));h,w=image.shape[:2];small=cv2.resize(image,(256,256));image_tensor=torch.from_numpy(small.copy()).permute(2,0,1)[None];prob=model.regions.probabilities(image_tensor)[0];proposals=model.regions.proposals(small,prob,.5);scale=np.array([w,h,w,h])/256;boxes=[(np.array(p['box'])*scale).tolist() for p in proposals]
   features,cosines=model.features(image,proposals,row['model']);cosines=torch.as_tensor(cosines).detach().float().cpu().numpy();index=int(cosines.argmax()) if len(cosines) else None;index=index if index is not None and cosines[index]>=0.5030017197132111 else None
   decision=model.decide(features);probabilities=np.array(decision['probabilities']);newindex=int(probabilities.argmax()) if len(probabilities) else None
   if newindex is not None and (probabilities[newindex]<policy['gate'] or (policy['require_none_winner'] and probabilities[newindex]<=decision['none_probability'])):newindex=None
   if row['scope']=='previous64':
    assert len(boxes)==len(row['candidates'])
    for a,b in zip(boxes,row['candidates']):assert np.allclose(a,b,atol=1e-6,rtol=0)
    if len(cosines):
     difference=float(np.max(np.abs(cosines-np.array(row['v47_scores']))));max_cosine_difference=max(max_cosine_difference,difference);assert difference<1e-4,difference
    basebox=None if index is None else boxes[index];assert (basebox is None)==(row['v47_bbox'] is None)
    if basebox is not None:assert np.allclose(basebox,row['v47_bbox'],atol=1e-6,rtol=0)
    reproduced+=1
   cache=[]
   if row['scope']=='previous64':
    for method in ['v47','v46']:
     b=row[method+'_bbox'];p=row[method+'_pose']
     if b is not None and p is not None:cache.append((b,p,method))
   result={k:row[k] for k in ['id','model','scope','source','image','intrinsic','center','diameter']};result.update(candidates=boxes,v47_scores=cosines.tolist(),v48_probabilities=[float(x) for x in decision['probabilities']],v48_none_probability=float(decision['none_probability']),can_advance=False)
   for method,chosen in [('v47',index),('v48',newindex)]:
    box=None if chosen is None else boxes[chosen];matrix=None;origin=None
    if box is not None:
     matches=[(p,origin) for b,p,origin in cache if np.allclose(b,box,atol=1e-6,rtol=0)]
     if matches:matrix,origin=matches[0];reused+=1
     else:matrix=estimate(image,np.array(row['intrinsic']),row['model'],box);origin='new_inference';cache.append((box,matrix,method));inferred+=1
    result[method+'_bbox']=box;result[method+'_pose']=matrix;result[method+'_pose_origin']=origin
   results.append(result);write(EVALROOT/'predictions.json',dict(rows=results));print('v48 frozen evaluation',len(results),'/',len(cases),row['id'],'accepted',index is not None,newindex is not None,flush=True)
 finally:pose.coarse_model.renderer.stop()
 write(EVALROOT/'inference-summary.json',dict(count=len(results),previous_candidate_and_baseline_reproduction_count=reproduced,max_baseline_cosine_difference=max_cosine_difference,cached_pose_uses=reused,new_pose_inferences=inferred,elapsed_seconds=time.monotonic()-started,answers_read=False,test_used_for_training=False,app_applied=False))
 write(EVALROOT/'predictions-frozen.json',dict(files={name:sha(EVALROOT/name) for name in ['predictions.json','inference-lock.json','inference-summary.json','compare.py','acquire.py','eval-acquisition.json','evaluation-selection.json']},model_freeze_sha256=sha(candidate/'frozen.json'),policy_freeze_sha256=policyhash,answers_read=False,app_applied=False))

if __name__=='__main__':
 try:main()
 finally:
  for child in multiprocessing.active_children():child.terminate();child.join(timeout=5)
