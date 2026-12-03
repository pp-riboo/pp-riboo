from geometry21 import *
def geometry_metrics(pred,pose,K,mesh):
 gtpos=(pose[:3,3]-mesh['center'])/mesh['diameter'];gd=gtpos/np.linalg.norm(gtpos);ang=float(angular(gd,np.array(pred['direction'])));rotation=np.array(pred['rotation_camera_to_world']);rotdeg=float(np.degrees(np.arccos(np.clip((np.trace(rotation.T@pose[:3,:3])-1)/2,-1,1))));reg=pred['registration'];err=None
 if reg.get('accepted'):
  v=mesh['vertices'][np.linspace(0,len(mesh['vertices'])-1,min(2000,len(mesh['vertices']))).astype(int)];A=np.array(pred['crop_matrix']);target,z=project(v,pose[:3,:3],gtpos,A@K);rr=np.array(reg['rotation_world_to_camera']);tv=np.array(reg['translation']);p=-rr.T@tv;estimated,zz=project(v,rr.T,p,np.array(pred['approximate_intrinsic_crop']));valid=z>0;err=float(np.linalg.norm(estimated[valid]-target[valid],axis=1).mean()) if valid.any() and np.all(zz[valid]>0) else 1e6
 return {'view_angle':ang,'rotation_error':rotdeg,'pose_accepted':bool(reg.get('accepted')),'reprojection_mean_px224':err,'precise5':bool(err is not None and err<=5),'precise10':bool(err is not None and err<=10)}
def policy(pred,records,score,angle):
 # Only inference-visible statistics determine acceptance; no test labels.
 candidates=[];fallback=np.array(records[pred['fallback_template']]['direction'])
 for f in pred['candidates']:
  if not f['accepted'] or f['rank_score']<score:continue
  rot=np.array(f['rotation_world_to_camera']);pos=-rot.T@np.array(f['translation']);d=pos/np.linalg.norm(pos)
  if float(angular(d,fallback))<=angle:candidates.append((f,d,rot.T))
 out={**pred}
 if candidates:
  f,d,rot=max(candidates,key=lambda r:r[0]['rank_score']);out.update(registration=f,direction=d.tolist(),rotation_camera_to_world=rot.tolist(),template=f['template'])
 else:
  t=records[pred['fallback_template']];out.update(registration={'accepted':False,'reason':'development_policy_abstention'},direction=t['direction'],rotation_camera_to_world=t['rotation'],template=pred['fallback_template'])
 return out
def summarize(rows):
 errors=[r['reprojection_mean_px224'] for r in rows if r['reprojection_mean_px224'] is not None]
 return {'count':len(rows),'view_within30':sum(r['view_angle']<=30 for r in rows),'view_mean_deg':float(np.mean([r['view_angle'] for r in rows])),'rotation_mean_deg':float(np.mean([r['rotation_error'] for r in rows])),'pose_accepted':sum(r['pose_accepted'] for r in rows),'precise5':sum(r['precise5'] for r in rows),'precise10':sum(r['precise10'] for r in rows),'accepted_reprojection_median_px224':float(np.median(errors)) if errors else None,'can_advance':False}
