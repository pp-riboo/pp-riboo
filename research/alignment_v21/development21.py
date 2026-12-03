from pipeline21 import *
from metrics21 import geometry_metrics,policy,summarize
def main():
 setup();rows=[r for r in read(OLD/'development-records.json') if r['split']=='dev'];manifest=read(OLD/'source/templates-development.json')['records'];p=Pipeline21();pred=[]
 for i,r in enumerate(rows):
  refs=[{**t,'path':str((OLD/t['path']).resolve())} for t in manifest[r['sequence']]['templates']];photo=OLD/r['path'];v=p.predict(photo,r['sequence'],photo.parent.parent/'mesh/gt_mesh.ply',refs);pred.append({**v,'path':r['path'],'sequence':r['sequence']})
  if i%20==0:print('Development pose',i,'/',len(rows),flush=True)
 dump(ROOT/'results/development-predictions.json',pred);candidates=[];meshcache={}
 for score in [0,8,16,32]:
  for angle in [30,60,180]:
   values=[]
   for r,v in zip(rows,pred):
    seq=r['sequence'];folder=(OLD/r['path']).parent.parent
    if seq not in meshcache:meshcache[seq]=normalized_mesh(folder/'mesh/gt_mesh.ply')
    out=policy(v,manifest[seq]['templates'],score,angle);pose=np.array(r['camera_to_world']);K=np.loadtxt(folder/'intrinsic'/f'{Path(r['path']).stem}.txt');values.append(geometry_metrics(out,pose,K,meshcache[seq]))
   metrics=summarize(values);objective=metrics['view_within30']+.5*metrics['precise5']-.3*(metrics['pose_accepted']-metrics['precise10']);candidates.append({'score_floor':score,'max_deviation_deg':angle,'objective':objective,'metrics':metrics})
 best=max(candidates,key=lambda c:(c['objective'],-c['metrics']['view_mean_deg']));dump(ROOT/'results/development-selection.json',{'candidates':candidates,'selected':best,'criterion':'viewWithin30 + .5*precise5 - .3*(accepted-precise10), development only'});print('Selected',best,flush=True)
 # Freeze all inference, geometry, scoring, and selection inputs BEFORE evaluation.
 sourcefiles=['utils21.py','geometry21.py','model21.py','pipeline21.py','metrics21.py','development21.py','evaluate21.py','score21.py','blind_guard21.py','predict21.py','train21.py','prepare21.py','protocol.json']
 dump(ROOT/'results/frozen.json',{'policy':best,'sources':{s:sha(ROOT/s) for s in sourcefiles},'checkpoint_sha256':sha(ROOT/'results/local.pt'),'baseline_lock_sha256':sha(OLD/'results/selection-before-external.json'),'v20_predictions_sha256':sha(OLD/'results/external-predictions.json'),'training_camera_sha256':sha(ROOT/'source/training-camera.json'),'development_predictions_sha256':sha(ROOT/'results/development-predictions.json'),'test_labels_used':False})
if __name__=='__main__':main()
