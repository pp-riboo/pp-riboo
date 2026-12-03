"""Post-freeze scoring of the fixed-policy regression; no tuning or training."""
from pathlib import Path
import sys
EVALROOT=Path(__file__).resolve().parent;RESEARCH=EVALROOT.parent
sys.path.insert(0,str(RESEARCH/'vision_v46_eval'))
import runtime46 as old
from runtime46 import np,cv2,Image,read,write,sha,overlap
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime,trimesh
from PIL import ImageDraw

def main():
 for name,digest in read(EVALROOT/'predictions-frozen.json')['files'].items():assert sha(EVALROOT/name)==digest
 rows=read(EVALROOT/'predictions.json')['rows'];assert len(rows)==64;geometry={};records=[];tiles=[]
 for row in rows:
  candidates=[RESEARCH/'region_v43/answers'/(row['id']+'.json'),RESEARCH/'confidence_v45/answers'/(row['id']+'.json'),RESEARCH/'vision_v46_eval/answers'/(row['id']+'.json')];answer=next((p for p in candidates if p.exists()),None);assert answer is not None
  gt=read(answer);R=cv2.Rodrigues(np.array(gt['rvec']))[0];t=np.array(gt['tvec']);K=np.array(row['intrinsic'])
  if row['model'] not in geometry:
   vertices=np.array(trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{row["model"]}/{row["model"]}.obj',force='mesh',process=False).vertices);geometry[row['model']]=vertices[::max(1,len(vertices)//2500)]
  vertices=geometry[row['model']]
  def project(rot,trans):
   camera=vertices@rot.T+trans;pixels=camera@K.T;return pixels[:,:2]/pixels[:,2:],camera[:,2]>0
  truth_uv,positive=project(R,t);truth=np.r_[truth_uv[positive].min(0),truth_uv[positive].max(0)];record=dict(id=row['id'],model=row['model'],scope=row['scope'])
  for method in ['v46','v47']:
   box=row[method+'_bbox'];pose=row[method+'_pose'];iou=overlap(box,truth);scores=row[method+'_scores'];top=int(np.argmax(scores)) if scores else None;top_iou=overlap(None if top is None else row['candidates'][top],truth)
   metric=dict(iou=iou,abstained=pose is None,pose_success=False,pixel_success=False,top_iou=top_iou)
   if pose is not None:
    pose=np.array(pose);angle=float(np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3]@R.T)-1)/2,-1,1))));translation=float(np.linalg.norm(pose[:3,3]-t)/row['diameter']);prediction,visible=project(pose[:3,:3],pose[:3,3]);pixel_error=float(np.linalg.norm(prediction-truth_uv,axis=1).mean()) if (visible&positive).all() else None;metric.update(rotation=angle,translation=translation,pose_success=angle<=10 and translation<=.1,pixel_success=pixel_error is not None and pixel_error<=5)
   record[method]=metric
  records.append(record);image=np.array(Image.open(RESEARCH/row['image']).convert('RGB'))
  for box,color in [(truth,(20,220,60)),(row['v46_bbox'],(240,70,70)),(row['v47_bbox'],(20,180,255))]:
   if box is not None:cv2.rectangle(image,tuple(np.round(box[:2]).astype(int)),tuple(np.round(box[2:]).astype(int)),color,2)
  tile=Image.fromarray(image).resize((384,256));draw=ImageDraw.Draw(tile);draw.rectangle((0,0,384,36),fill='white');draw.text((3,2),row['id'],fill='black');draw.text((3,17),f'ROI {record["v46"]["iou"]:.2f} -> {record["v47"]["iou"]:.2f}; pose {int(record["v47"]["pose_success"])}',fill='black');tiles.append(tile)
 summary={}
 for scope in ['previous48','fresh16','all']:
  selected=[r for r in records if scope=='all' or r['scope']==scope];summary[scope]={}
  for method in ['v46','v47']:
   metrics=[r[method] for r in selected];summary[scope][method]=dict(count=len(metrics),mean_iou=float(np.mean([m['iou'] for m in metrics])),correct=sum(m['iou']>=.5 for m in metrics),wrong_accepted=sum(not m['abstained'] and m['iou']<.5 for m in metrics),abstained=sum(m['abstained'] for m in metrics),pose_success=sum(m['pose_success'] for m in metrics),pixel_success=sum(m['pixel_success'] for m in metrics),top_correct=sum(m['top_iou']>=.5 for m in metrics))
 parent=read(RESEARCH/'vision_v46_eval/comparison.json')['summary']
 for scope in summary:
  for field in ['correct','wrong_accepted','abstained','pose_success','pixel_success','top_correct']:assert summary[scope]['v46'][field]==parent[scope]['finetuned'][field]
  assert np.isclose(summary[scope]['v46']['mean_iou'],parent[scope]['finetuned']['mean_iou'])
 output=dict(summary=summary,rows=records,new_independent_test=False,regression_only=True,historical_scope_names=True,policy_recalibrated=False,training_or_retuning_from_answers=False,assembly_error_detection_measured=False,app_applied=False,baseline_metrics_reproduced=True)
 write(EVALROOT/'comparison.json',output);folder=EVALROOT/'previews';folder.mkdir(exist_ok=True)
 for start in range(0,len(tiles),16):
  sheet=Image.new('RGB',(1536,1024),'white')
  for j,tile in enumerate(tiles[start:start+16]):sheet.paste(tile,((j%4)*384,(j//4)*256))
  sheet.save(folder/f'regression-{start//16+1}.png')
 print(__import__('json').dumps(summary),flush=True)
if __name__=='__main__':main()
