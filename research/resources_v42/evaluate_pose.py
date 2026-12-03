"""Post-freeze evaluation only; never imported by inference or training."""
import runtime
from runtime import ROOT
import json,hashlib,numpy as np,cv2,trimesh
from PIL import Image,ImageDraw
lock=json.loads((ROOT/'pose-frozen.json').read_text())
for f,h in lock['files'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
rows=json.loads((ROOT/'megapose-real.json').read_text())['rows'];results=[];tiles=[]
for row in rows:
 gt=json.loads((ROOT/'answers'/(row['id']+'.json')).read_text());R=cv2.Rodrigues(np.array(gt['rvec']))[0];t=np.array(gt['tvec'])
 p=np.array(row['megapose_pose']);angle=float(np.degrees(np.arccos(np.clip((np.trace(p[:3,:3]@R.T)-1)/2,-1,1))));translation=float(np.linalg.norm(p[:3,3]-t)/row['diameter'])
 mesh=trimesh.load(ROOT/row['mesh'],process=False);v=np.array(mesh.vertices)[::max(1,len(mesh.vertices)//2000)];K=np.array(row['intrinsic'])
 def project(rot,trans):
  q=v@rot.T+trans;uv=q@K.T;return uv[:,:2]/uv[:,2:],q[:,2]>0
 g,gv=project(R,t);q,qv=project(p[:3,:3],p[:3,3]);reproject=float(np.linalg.norm(g-q,axis=1).mean()) if (gv&qv).all() else None
 results.append(dict(id=row['id'],category=row['category'],rotation_degrees=angle,translation_over_diameter=translation,reprojection_pixels=reproject,pose_success=angle<=10 and translation<=.1,pixel_success=reproject is not None and reproject<=5,baseline_accepted=row['baseline_accepted'],seconds=row['megapose_seconds']))
 im=np.array(Image.open(ROOT/row['image']).convert('RGB'))
 for uv,color in [(g[gv],(30,220,80)),(q[qv],(245,60,60))]:
  uv=np.clip(uv,-3000,3000).astype('int32');hull=cv2.convexHull(uv);cv2.polylines(im,[hull],True,color,2)
 tile=Image.fromarray(im).resize((384,256));tile=tile.convert('RGB');d=ImageDraw.Draw(tile);d.rectangle((0,0,384,36),fill='white');d.text((5,3),row['id'],fill='black');d.text((5,18),f'rot {angle:.1f} deg | t/diam {translation:.2f}',fill='black');tiles.append(tile)
summary=dict(count=len(rows),baseline_v26r1=dict(accepted=sum(r['baseline_accepted'] for r in rows),pose_success=0,all_abstained=not any(r['baseline_accepted'] for r in rows)),megapose=dict(pose_success=sum(r['pose_success'] for r in results),pixel_success=sum(r['pixel_success'] for r in results),median_rotation_degrees=float(np.median([r['rotation_degrees'] for r in results])),median_translation_over_diameter=float(np.median([r['translation_over_diameter'] for r in results])),median_seconds=float(np.median([r['seconds'] for r in results]))),rows=results,test_tuning=False,previously_used_benchmark=True,new_independent_source=False,assembly_error_detection_measured=False,app_applied=False)
(ROOT/'pose-comparison.json').write_text(json.dumps(summary,indent=2))
sheet=Image.new('RGB',(4*384,4*256),'white')
for i,tile in enumerate(tiles):sheet.paste(tile,((i%4)*384,(i//4)*256))
sheet.save(ROOT/'pose-previews/comparison.png');print(json.dumps({k:v for k,v in summary.items() if k!='rows'}))
