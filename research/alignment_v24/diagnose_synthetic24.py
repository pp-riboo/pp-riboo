"""Post-score attribution only. Cannot modify checkpoints, policy or primary results."""
from pipeline24 import *
from geometry21 import project

def main():
 setup();assert (ROOT/'results/synthetic-metrics.json').exists();rows=read(ROOT/'synthetic/manifest.json');truth={r['id']:r for r in read(ROOT/'synthetic/truth.json')};p=Pipeline24();policy=read(ROOT/'results/frozen.json')['policy'];out=[]
 for row in rows:
  t=truth[row['id']]
  if t['condition']!='clutter':continue
  raw=p.predict24(ROOT/row['path'],row['sequence'],R/row['mesh'],refs_for(row['sequence'],True));m=p.reference_bank['mesh'];v=m['vertices'][np.linspace(0,len(m['vertices'])-1,min(2000,len(m['vertices']))).astype(int)];errors=[]
  for c in raw['candidates']:
   A=np.array(c['crop_matrix']);target,z=project(v,np.array(t['rotation_camera_to_world']),np.array(t['position_normalized']),A@np.array(t['intrinsic']));rr=np.array(c['rotation_world_to_camera']);pos=-rr.T@np.array(c['translation']);estimated,zz=project(v,rr.T,pos,np.array(c['approximate_intrinsic_crop']));error=float(np.linalg.norm(target-estimated,axis=1).mean()*224/(A[0,0]*t['full_mask_bbox_side'])) if np.all(zz>0) else 1e6;errors.append({'error':error,'support_score':c['support_score'],'frame_fraction':c['frame_fraction'],'positive_fraction':c['positive_fraction'],'proposal':c['proposal']})
  gt=np.array(Image.open(ROOT/t['mask']).resize((256,256),Image.Resampling.NEAREST))>0;mask=raw['masks'][raw['ranked_proposal']]>0;good=[c for c in errors if c['error']<=5];out.append({'id':row['id'],'sequence':row['sequence'],'ranked_roi_iou':float((mask&gt).sum()/max(1,(mask|gt).sum())),'valid_geometry_candidates':len(errors),'potential_good5_candidates':len(good),'best_candidate_error':min([c['error'] for c in errors],default=None),'highest_good_score':max([c['support_score'] for c in good],default=None),'highest_any_score':max([c['support_score'] for c in errors],default=None),'threshold':policy['threshold'],'can_advance':False});print('Synthetic failure attribution',len(out),flush=True)
 dump(ROOT/'results/synthetic-diagnosis.json',{'post_score_only':True,'no_training_or_threshold_change':True,'cases':out,'no_valid_candidates':sum(r['valid_geometry_candidates']==0 for r in out),'has_good_geometry_but_rejected':sum(r['potential_good5_candidates']>0 for r in out),'no_good_geometry':sum(r['potential_good5_candidates']==0 for r in out)});print(out,flush=True)
if __name__=='__main__':main()
