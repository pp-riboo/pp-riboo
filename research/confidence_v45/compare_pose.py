"""Same ranking and MegaPose for both methods; only confidence acceptance differs."""
from confidence import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime
import pandas as pd,time,multiprocessing
from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
from megapose.inference.utils import load_pose_models
from megapose.inference.pose_estimator import PoseEstimator
from megapose.inference.types import ObservationTensor
from megapose.utils.tensor_collection import PandasTensorCollection

def main():
 setup();assert not(HERE/'predictions-frozen.json').exists();lock=read(HERE/'frozen.json')
 for p,h in lock['sources'].items():assert sha(HERE/p)==h
 assert sha(OUT/'selected.json')==lock['v44_selected_sha256'];assert sha(HERE/'reference-directions.json')==lock['directions_sha256']
 write(HERE/'inference-lock.json',dict(frozen_sha256=sha(HERE/'frozen.json'),script_sha256=sha(Path(__file__)),gt_read=False))
 old=read(OUT/'predictions.json')['rows'];fresh=read(HERE/'eval-acquisition.json')['rows'];geometry={r['model']:{k:r[k] for k in ['center','diameter']} for r in old};cases=[dict(r,scope='previous32',previous_scope=r['scope']) for r in old]+[dict(r,**geometry[r['model']],scope='fresh16',source=r['path']) for r in fresh]
 calibrated=CalibratedRegions();m=calibrated.regions;keys=sorted(geometry);banks={k:m.bank(k,[RESEARCH/'resources_v42/cache'/k/'templates'/f'{i:03d}-0.png' for i in range(72)]) for k in keys};ds=RigidObjectDataset([RigidObject(k,RESEARCH/f'external_v18/public/pixie/dataset/{k}/{k}.obj',mesh_units='m') for k in keys]);coarse,refiner,_=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),RESEARCH/'resources_v42/models');pose=PoseEstimator(refiner,coarse,bsz_images=16).cuda().eval();results=[]
 try:
  for r in cases:
   im=np.array(Image.open(RESEARCH/r['image']).convert('RGB'));h,w=im.shape[:2];small=cv2.resize(im,(256,256));prob=m.probabilities(tensor(small)[None])[0];props=m.proposals(small,prob,.5);decision=calibrated.decide(props,banks[r['model']]);scale=np.array([w,h,w,h])/256
   oldbox=None if decision['baseline_chosen'] is None else (np.array(decision['baseline_chosen']['box'])*scale).tolist();newbox=None if decision['chosen'] is None else (np.array(decision['chosen']['box'])*scale).tolist();topbox=None if decision['index'] is None else (np.array(props[decision['index']]['box'])*scale).tolist()
   if r['scope']=='previous32':
    assert (oldbox is None)==(r['new_bbox'] is None)
    if oldbox is not None:assert np.allclose(oldbox,r['new_bbox'],atol=1e-5)
   prediction=None;seconds=0.;reused=False
   if oldbox is not None or newbox is not None:
    if r['scope']=='previous32' and r['new_pose'] is not None:prediction=r['new_pose'];reused=True
    else:
     detections=PandasTensorCollection(infos=pd.DataFrame([dict(label=r['model'],batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([topbox],dtype=torch.float32)).cuda();obs=ObservationTensor.from_numpy(im,None,np.array(r['intrinsic'])).cuda();start=time.monotonic();out,_=pose.run_inference_pipeline(obs,detections,n_refiner_iterations=5,n_pose_hypotheses=1);prediction=out.poses[0].cpu().tolist();seconds=time.monotonic()-start
   record={k:r[k] for k in ['id','model','scope','source','image','intrinsic','center','diameter']};record.update(baseline_bbox=oldbox,baseline_pose=prediction if oldbox is not None else None,new_bbox=newbox,new_pose=prediction if newbox is not None else None,top_bbox=topbox,confidence=decision['confidence'],rank_scores=decision['rank_scores'],can_advance=False,reused_v44_pose=reused,seconds=seconds);results.append(record);write(HERE/'predictions.json',dict(rows=results));print('v45 comparison',len(results),r['id'],'accept',oldbox is not None,'->',newbox is not None,flush=True)
 finally:pose.coarse_model.renderer.stop()
 write(HERE/'predictions-frozen.json',dict(files={p:sha(HERE/p) for p in ['frozen.json','predictions.json','inference-lock.json','compare_pose.py']},gt_read=False,app_applied=False))
if __name__=='__main__':
 try:main()
 finally:
  for child in multiprocessing.active_children():child.terminate();child.join(timeout=5)
