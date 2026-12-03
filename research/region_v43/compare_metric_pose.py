"""Frozen CAD region + unchanged MegaPose; no evaluation answers imported."""
from metric_regions import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime
import pandas as pd,time,multiprocessing
from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
from megapose.inference.utils import load_pose_models
from megapose.inference.pose_estimator import PoseEstimator
from megapose.inference.types import ObservationTensor
from megapose.utils.tensor_collection import PandasTensorCollection
def main():
 setup();assert not(ROOT/'target_metric/predictions-frozen.json').exists();lock=read(ROOT/'target_metric/policy-frozen.json')
 assert sha(ROOT/'foreground.pt')==lock['model_sha256'];assert sha(RESEARCH/'alignment_v22/results/ranker.pt')==lock['ranker_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 # Bind the inference code before opening evaluation RGB.
 assert sha(ROOT/'target_metric/model.pt')==lock['metric_sha256']
 sourcefiles=[ROOT/'compare_metric_pose.py',ROOT/'regions.py',ROOT/'common.py']
 write(ROOT/'target_metric/inference-lock.json',dict(files={p.name:sha(p) for p in sourcefiles},frozen_model_sha256=sha(ROOT/'target_metric/policy-frozen.json'),ground_truth_read=False))
 old=read(RESEARCH/'resources_v42/megapose-real.json')['rows'];fresh=read(ROOT/'eval-acquisition.json')['rows'];cases=[dict(r,image=str((RESEARCH/'resources_v42'/r['image']).resolve()),scope='previous16',baseline_pose=r['megapose_pose'],baseline_bbox=r['bbox']) for r in old]
 geometry={r['model']:{k:r[k] for k in ['center','diameter','mesh']} for r in old}
 for r in fresh:cases.append(dict(r,**geometry[r['model']],image=str((ROOT/r['image']).resolve()),scope='new_frames_same_models'))
 regions=MetricRegions();baseline=Detector().cuda().eval();baseline.load_state_dict(torch.load(RESEARCH/'alignment_v20/results/detector.pt',weights_only=True,map_location='cpu')['state'])
 for key in sorted(geometry):regions.bank(key,[RESEARCH/'resources_v42/cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)])
 ds=RigidObjectDataset([RigidObject(k,RESEARCH/f'external_v18/public/pixie/dataset/{k}/{k}.obj',mesh_units='m') for k in sorted(geometry)])
 coarse,refiner,_=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),RESEARCH/'resources_v42/models');pose=PoseEstimator(refiner,coarse,bsz_images=16).cuda().eval();results=[];preview=ROOT/'target_metric/previews';preview.mkdir(exist_ok=True)
 def estimate(image,K,key,box):
  if box is None:return None,0.
  d=PandasTensorCollection(infos=pd.DataFrame([dict(label=key,batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([box],dtype=torch.float32)).cuda();o=ObservationTensor.from_numpy(image,None,K).cuda();start=time.monotonic();p,_=pose.run_inference_pipeline(o,d,n_refiner_iterations=5,n_pose_hypotheses=1);return p.poses[0].cpu().tolist(),time.monotonic()-start
 try:
  for r in cases:
   image=np.array(Image.open(r['image']).convert('RGB'));h,w=image.shape[:2];small=cv2.resize(image,(256,256));prob=regions.probabilities(tensor(small)[None])[0];props=regions.proposals(small,prob,lock['policy']['threshold']);chosen=regions.choose(props,regions.banks[r['model']],lock['policy']['gate']);box=None if chosen is None else (np.array(chosen['box'])*np.array([w,h,w,h])/256).tolist();K=np.array(r['intrinsic'])
   prediction,seconds=estimate(image,K,r['model'],box)
   if r['scope']!='previous16':
    with torch.inference_mode():p=baseline(tensor(cv2.resize(image,(320,320)))[None].cuda().float()).sigmoid()[0,0].cpu().numpy()>.4
    yy,xx=np.where(p);oldbox=[float(xx.min()/320*w),float(yy.min()/320*h),float((xx.max()+1)/320*w),float((yy.max()+1)/320*h)] if len(xx) else [0,0,w,h];oldpose,oldseconds=estimate(image,K,r['model'],oldbox)
   else:oldbox=r['baseline_bbox'];oldpose=r['baseline_pose'];oldseconds=r['megapose_seconds']
   output=dict(id=r['id'],model=r['model'],scope=r['scope'],source=r.get('source',r.get('path')),intrinsic=r['intrinsic'],center=r['center'],diameter=r['diameter'],image=str(Path(r['image']).relative_to(RESEARCH)).replace('\\','/'),baseline_bbox=oldbox,baseline_pose=oldpose,new_bbox=box,new_pose=prediction,region_candidates=len(props),cad_score=None if chosen is None else chosen['cad_score'],new_seconds=seconds,baseline_seconds=oldseconds,can_advance=False)
   results.append(output);write(ROOT/'target_metric/predictions.json',dict(rows=results));canvas=image.copy();cv2.rectangle(canvas,tuple(np.round(oldbox[:2]).astype(int)),tuple(np.round(oldbox[2:]).astype(int)),(240,80,80),2)
   if box is not None:cv2.rectangle(canvas,tuple(np.round(box[:2]).astype(int)),tuple(np.round(box[2:]).astype(int)),(20,200,255),2)
   Image.fromarray(canvas).save(preview/(r['id']+'-regions.png'));print('frozen comparison',len(results),r['id'],'region',box is not None,flush=True)
 finally:pose.coarse_model.renderer.stop()
 write(ROOT/'target_metric/predictions-frozen.json',dict(files={n:sha(ROOT/n) for n in ['target_metric/predictions.json','target_metric/inference-lock.json','target_metric/policy-frozen.json','compare_metric_pose.py']},answers_read=False,policy_changed_after_test=False))
if __name__=='__main__':
 try:main()
 finally:
  for p in multiprocessing.active_children():p.terminate();p.join(timeout=5)
