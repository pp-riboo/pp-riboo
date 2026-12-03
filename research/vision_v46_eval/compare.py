"""Frozen old pipeline vs aspect/roll correction vs actual CNN finetuning."""
from runtime46 import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime,urllib.request,io,time,multiprocessing
import pandas as pd
from megapose.datasets.object_dataset import RigidObject,RigidObjectDataset
from megapose.inference.utils import load_pose_models
from megapose.inference.pose_estimator import PoseEstimator
from megapose.inference.types import ObservationTensor
from megapose.utils.tensor_collection import PandasTensorCollection

def acquire():
 selection=read(HERE/'evaluation-selection.json');dest=HERE/'eval-images';dest.mkdir(exist_ok=True);rows=[]
 for c in selection['fresh_cases']:
  with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{selection["commit"]}/{c["path"]}',timeout=60) as response:b=response.read(20_000_001)
  assert len(b)==c['size'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==c['blob_sha'];im=np.array(Image.open(io.BytesIO(b)).convert('RGB'));h,w=im.shape[:2];cal=read(RESEARCH/'resources_v42/sources'/f'{c["model"]}-calibration.json');K=np.array(cal['intrinsics_mtx']);im=cv2.undistort(im,K,np.array(cal['dist_coeffs']));size=(round(w*640/max(w,h)),round(h*640/max(w,h)));K[0]*=size[0]/w;K[1]*=size[1]/h;p=dest/(c['id']+'.png');Image.fromarray(cv2.resize(im,size)).save(p);rows.append(dict(c,image=p.relative_to(RESEARCH).as_posix(),intrinsic=K.tolist(),source=c['path'],processed_sha256=sha(p),exif_removed=True));print('v46 public RGB',len(rows),flush=True)
 write(HERE/'eval-acquisition.json',dict(rows=rows,gt_read=False,uploaded=False));return rows

def main():
 setup();assert not(HERE/'predictions-frozen.json').exists();lock=read(HERE/'frozen.json')
 assert sha(RESEARCH/'vision_v46/frozen.json')==lock['cnn_freeze_sha256'];assert sha(HERE/'evaluation-selection.json')==lock['eval_selection_sha256'];assert sha(OUT/'selected.json')==lock['v44_selected_sha256']
 for p,h in lock['sources'].items():assert sha(HERE/p)==h
 write(HERE/'inference-lock.json',dict(model_freeze_sha256=sha(HERE/'frozen.json'),script_sha256=sha(Path(__file__)),gt_read=False))
 fresh=read(HERE/'eval-acquisition.json')['rows'] if (HERE/'eval-acquisition.json').exists() else acquire();old=read(RESEARCH/'confidence_v45/predictions.json')['rows'];geometry={r['model']:{k:r[k] for k in ['center','diameter']} for r in old};cases=[dict(r,scope='previous48') for r in old]+[dict(r,**geometry[r['model']],scope='fresh16') for r in fresh];m=CorrectedMatching()
 for key in sorted(geometry):
  paths=[RESEARCH/'resources_v42/cache'/key/'templates'/f'{i:03d}-0.png' for i in range(72)];m.bank(key,paths);m.regions.bank(key,paths)
 ds=RigidObjectDataset([RigidObject(k,RESEARCH/f'external_v18/public/pixie/dataset/{k}/{k}.obj',mesh_units='m') for k in sorted(geometry)]);coarse,refiner,_=load_pose_models('coarse-rgb-906902141','refiner-rgb-653307694',ds,True,dict(n_workers=1,preload_cache=False),RESEARCH/'resources_v42/models');pose=PoseEstimator(refiner,coarse,bsz_images=16).cuda().eval();results=[]
 def estimate(im,K,key,box):
  det=PandasTensorCollection(infos=pd.DataFrame([dict(label=key,batch_im_id=0,instance_id=0,score=1.)]),bboxes=torch.tensor([box],dtype=torch.float32)).cuda();obs=ObservationTensor.from_numpy(im,None,K).cuda();p,_=pose.run_inference_pipeline(obs,det,n_refiner_iterations=5,n_pose_hypotheses=1);return p.poses[0].cpu().tolist()
 try:
  for r in cases:
   im=np.array(Image.open(RESEARCH/r['image']).convert('RGB'));h,w=im.shape[:2];small=cv2.resize(im,(256,256));prob=m.regions.probabilities(tensor(small)[None])[0];props=m.regions.proposals(small,prob,.5);sims=m.scores(im,props,r['model']);scale=np.array([w,h,w,h])/256;old_choice=m.regions.choose(props,m.regions.reference_descriptors[r['model']],.2);basebox=None if old_choice is None else (np.array(old_choice['box'])*scale).tolist();cache=[]
   if r['scope']=='previous48':
    assert (basebox is None)==(r['baseline_bbox'] is None)
    if basebox is not None:assert np.allclose(basebox,r['baseline_bbox']);cache.append((basebox,r['baseline_pose']))
   elif basebox is not None:cache.append((basebox,estimate(im,np.array(r['intrinsic']),r['model'],basebox)))
   result={k:r[k] for k in ['id','model','scope','source','image','intrinsic','center','diameter']};result.update(v44_bbox=basebox,v44_pose=None if basebox is None else cache[0][1],candidates=[(np.array(p['box'])*scale).tolist() for p in props],can_advance=False)
   for method,similarities in sims.items():
    index,scores=choose(similarities,lock['policies'][method]);box=None if index is None else (np.array(props[index]['box'])*scale).tolist();prediction=None
    if box is not None:
     matches=[p for b,p in cache if np.allclose(b,box)]
     if matches:prediction=matches[0]
     else:prediction=estimate(im,np.array(r['intrinsic']),r['model'],box);cache.append((box,prediction))
    result[method+'_bbox']=box;result[method+'_pose']=prediction;result[method+'_scores']=scores
   results.append(result);write(HERE/'predictions.json',dict(rows=results));print('v46 frozen comparison',len(results),r['id'],flush=True)
 finally:pose.coarse_model.renderer.stop()
 write(HERE/'predictions-frozen.json',dict(files={p:sha(HERE/p) for p in ['frozen.json','predictions.json','inference-lock.json','compare.py']},gt_read=False,app_applied=False))
if __name__=='__main__':
 try:main()
 finally:
  for child in multiprocessing.active_children():child.terminate();child.join(timeout=5)
