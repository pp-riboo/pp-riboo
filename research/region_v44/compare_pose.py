"""Frozen v44 selection with unchanged MegaPose; no test ground truth."""
from spatial import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime
import pandas as pd,time,multiprocessing
from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
from megapose.inference.utils import load_pose_models
from megapose.inference.pose_estimator import PoseEstimator
from megapose.inference.types import ObservationTensor
from megapose.utils.tensor_collection import PandasTensorCollection

def main():
 setup();assert not(OUT/'predictions-frozen.json').exists();lock=read(OUT/'selected.json')
 assert sha(OUT/lock['model_file'])==lock['scorer_sha256']
 for p,h in lock['sources'].items():assert sha(OUT/p)==h
 for p,h in lock['parents'].items():assert sha(RESEARCH/p)==h
 write(OUT/'inference-lock.json',dict(frozen_sha256=sha(OUT/'selected.json'),script_sha256=sha(Path(__file__)),test_answers_read=False))
 rows=read(ROOT/'target_metric/predictions.json')['rows'];regions=SpatialRegions(True);regions.head.load_state_dict(torch.load(OUT/lock['model_file'],weights_only=True,map_location='cpu')['state']);keys=sorted({r['model'] for r in rows});banks={k:regions.bank(k,[RESEARCH/'resources_v42/cache'/k/'templates'/f'{i:03d}-0.png' for i in range(72)]) for k in keys}
 ds=RigidObjectDataset([RigidObject(k,RESEARCH/f'external_v18/public/pixie/dataset/{k}/{k}.obj',mesh_units='m') for k in keys]);coarse,refiner,_=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),RESEARCH/'resources_v42/models');pose=PoseEstimator(refiner,coarse,bsz_images=16).cuda().eval();results=[]
 try:
  for r in rows:
   image=np.array(Image.open(RESEARCH/r['image']).convert('RGB'));h,w=image.shape[:2];small=cv2.resize(image,(256,256));prob=regions.probabilities(tensor(small)[None])[0];props=regions.proposals(small,prob,.5);chosen=regions.choose(props,banks[r['model']],lock['policy']['gate']);box=None if chosen is None else (np.array(chosen['box'])*np.array([w,h,w,h])/256).tolist();prediction=None;seconds=0.
   if box is not None:
    detections=PandasTensorCollection(infos=pd.DataFrame([dict(label=r['model'],batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([box],dtype=torch.float32)).cuda();obs=ObservationTensor.from_numpy(image,None,np.array(r['intrinsic'])).cuda();start=time.monotonic();p,_=pose.run_inference_pipeline(obs,detections,n_refiner_iterations=5,n_pose_hypotheses=1);prediction=p.poses[0].cpu().tolist();seconds=time.monotonic()-start
   with torch.inference_mode():scores=regions.head(torch.stack([pair_features(p['descriptor'],banks[r['model']]) for p in props])).sigmoid().cpu().tolist() if props else []
   candidates=[dict(box=(np.array(p['box'])*np.array([w,h,w,h])/256).tolist(),score=s) for p,s in zip(props,scores)]
   result={k:r[k] for k in ['id','model','scope','source','intrinsic','center','diameter','image']};result.update(new_bbox=box,new_pose=prediction,seconds=seconds,candidates=candidates,cad_score=None if chosen is None else chosen['cad_score'],can_advance=False);results.append(result);write(OUT/'predictions.json',dict(rows=results));print('v44 frozen inference',len(results),r['id'],'region',box is not None,flush=True)
 finally:pose.coarse_model.renderer.stop()
 write(OUT/'predictions-frozen.json',dict(files={n:sha(OUT/n) for n in ['selected.json','predictions.json','inference-lock.json','compare_pose.py']},test_answers_read=False,app_applied=False))
if __name__=='__main__':
 try:main()
 finally:
  for p in multiprocessing.active_children():p.terminate();p.join(timeout=5)
