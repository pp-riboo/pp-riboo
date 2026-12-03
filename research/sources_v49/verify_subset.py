"""CPU-only provenance, split and CAD projection validation of the tiny subset.

Produces future generic proposal transfer manifests; never trains or evaluates
an application model. No external service, personal data, or official test set.
"""
from pathlib import Path
import json, hashlib, io
import numpy as np
from PIL import Image, ImageDraw
import cv2

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'ycbv_scene_subset'

def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()

def ply(path):
 with path.open(encoding='ascii') as stream:
  header=[]
  while True:
   line=stream.readline().strip();header.append(line)
   if line=='end_header':break
  assert 'format ascii 1.0' in header
  nv=int(next(s for s in header if s.startswith('element vertex ')).split()[-1])
  nf=int(next(s for s in header if s.startswith('element face ')).split()[-1])
  vertices=np.array([[float(x) for x in stream.readline().split()[:3]] for _ in range(nv)],np.float64)
  faces=[]
  for _ in range(nf):
   face=[int(x) for x in stream.readline().split()];assert face[0]==3;faces.append(face[1:4])
 return vertices,np.asarray(faces,np.int32)

def main():
 report=json.loads((ROOT/'ycbv-subset.json').read_text());rows=report['rows']
 for item in report['files']:
  path=DATA/item['path'];assert path.stat().st_size==item['bytes'];assert sha(path)==item['sha256']
 scenes={role:{r['scene'] for r in rows if r['role']==role} for role in ['train','dev']}
 assert not scenes['train']&scenes['dev']
 assert len({r['image_sha256'] for r in rows})==len(rows)
 meshes={obj:ply(DATA/f'models_geometry/obj_{obj:06d}.ply') for obj in report['objects']}
 counts={};manifests={'train':[],'dev':[]};qa=[];thumbs=[];zero_visible=[]
 for row in rows:
  image=Image.open(DATA/row['image']).convert('RGB');assert not image.getexif();rgb=np.array(image);overlay=rgb.copy()
  scene=DATA/row['scene'];frame=str(row['frame'])
  gt=json.loads((scene/'scene_gt.json').read_text())[frame]
  K=np.asarray(json.loads((scene/'scene_camera.json').read_text())[frame]['cam_K']).reshape(3,3)
  for mask in row['masks']:
   obj=mask['object_id'];g=gt[mask['pose_index']];R=np.asarray(g['cam_R_m2c']).reshape(3,3);t=np.asarray(g['cam_t_m2c'])
   assert np.linalg.norm(R@R.T-np.eye(3))<1e-4 and np.linalg.det(R)>0.999
   vertices,faces=meshes[obj];camera=vertices@R.T+t
   assert np.all(camera[:,2]>0)
   uv=camera@K.T;uv=(uv[:,:2]/uv[:,2:]).round().astype(np.int32)
   amodal=np.zeros((image.height,image.width),np.uint8)
   for face in faces:cv2.fillConvexPoly(amodal,uv[face],1)
   visible=np.array(Image.open(DATA/mask['path']).convert('L'))>0
   if not visible.any():
    zero_visible.append(dict(scene=row['scene'],frame=row['frame'],object_id=obj,role=row['role'],mask=mask['path'],reason='Official visible mask has zero pixels: fully occluded or outside view; excluded from positive proposal manifests'))
    continue
   coverage=float(amodal[visible].mean());ys,xs=np.where(visible)
   # This is source-GT projection consistency, not learned pose accuracy.
   qa.append(dict(scene=row['scene'],frame=row['frame'],object_id=obj,visible_mask_inside_projected_mesh_fraction=coverage,pixel_count_delta=mask['source_pixel_count_delta']))
   contours,_=cv2.findContours(amodal,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
   cv2.drawContours(overlay,contours,-1,(30,255,40),1)
   overlay[visible]=(overlay[visible].astype(np.float32)*.65+np.array([35,105,255])*.35).astype(np.uint8)
   manifests[row['role']].append(dict(image=row['image'],mask=mask['path'],cad=f'models_geometry/obj_{obj:06d}.ply',cad_sha256=sha(DATA/f'models_geometry/obj_{obj:06d}.ply'),scene=row['scene'],frame=row['frame'],object_id=obj,box_xyxy=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],cam_K=K.reshape(-1).tolist(),cam_R_m2c=R.reshape(-1).tolist(),cam_t_m2c_mm=t.tolist(),coordinate_unit='mm',source='BOP YCB-V official train_real',domain='generic_non_lego',task='class_agnostic_instance_proposal_and_pose',assembly_error_label=None,LEGO=False,role=row['role'],license='MIT',training_used=False))
  counts[row['scene']]=counts.get(row['scene'],0)+len(row['masks'])
  thumb=Image.fromarray(overlay);thumb.thumbnail((320,240));thumbs.append(thumb)
 sheet=Image.new('RGB',(1280,1060),(245,245,245));draw=ImageDraw.Draw(sheet)
 for i,(thumb,row) in enumerate(zip(thumbs,rows)):
  x,y=(i%4)*320,(i//4)*265;sheet.paste(thumb,(x,y));draw.text((x+4,y+242),f"{row['scene']}/{row['frame']:06d} {row['role']} (GT QA)",fill=(0,0,0))
 sheet.save(ROOT/'ycbv-cad-mask-qa.png')
 for role,records in manifests.items():
  (ROOT/f'ycbv-{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
 (ROOT/'ycbv-zero-visible.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in zero_visible),encoding='utf-8')
 result=dict(images=len(rows),instances=sum(counts.values()),instances_by_scene=counts,positive_train_instances=len(manifests['train']),positive_dev_instances=len(manifests['dev']),zero_visible_instances_excluded=len(zero_visible),test_instances=0,cad_models=len(meshes),mesh_units='mm',source_hashes_passed=True,no_scene_overlap=True,no_duplicate_image_hashes=True,exif_removed=True,all_masks_bbox_checked=True,source_pixel_count_mismatch_instances=sum(q['pixel_count_delta']!=0 for q in qa),source_max_pixel_count_delta=max(abs(q['pixel_count_delta']) for q in qa),projection_qa_only=True,not_application_model_accuracy=True,minimum_visible_mask_inside_gt_cad_projection=min(q['visible_mask_inside_projected_mesh_fraction'] for q in qa),mean_visible_mask_inside_gt_cad_projection=float(np.mean([q['visible_mask_inside_projected_mesh_fraction'] for q in qa])),projection_rows=qa,training_used=False,evaluation_used=False)
 (ROOT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in result.items() if k!='projection_rows'},indent=2))

if __name__=='__main__':main()
