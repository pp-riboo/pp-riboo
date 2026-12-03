"""Read pose answers only after every v47/v48 prediction is frozen."""
from pathlib import Path
import sys,json,hashlib,urllib.request
EVALROOT=Path(__file__).resolve().parent;RESEARCH=EVALROOT.parent

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def overlap(a,b):
 if a is None or b is None:return 0.
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);intersection=float(np.prod(np.maximum(hi-lo,0)));aa=float(np.prod(np.maximum(np.array(a[2:])-a[:2],0)));bb=float(np.prod(np.maximum(np.array(b[2:])-b[:2],0)));return intersection/max(aa+bb-intersection,1e-9)

def main():
 frozen=read(EVALROOT/'predictions-frozen.json')
 for name,digest in frozen['files'].items():assert sha(EVALROOT/name)==digest
 assert sha(RESEARCH/'target_v48/frozen.json')==frozen['model_freeze_sha256']
 assert sha(RESEARCH/'target_v48_policy/frozen.json')==frozen['policy_freeze_sha256']
 # Dependencies do not load a learned model; scoring is CPU geometry only.
 global np
 import numpy as np,cv2
 from PIL import Image,ImageDraw
 sys.path.insert(0,str(RESEARCH/'resources_v42'));import runtime,trimesh
 tree=read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json');index={r['path']:r for r in tree['tree']};rows=read(EVALROOT/'predictions.json')['rows'];assert len(rows)==80
 answers=EVALROOT/'answers';answers.mkdir(exist_ok=True);meshes={};records=[];tiles={};answer_records=[]
 for row in rows:
  assert sha(RESEARCH/'target_v48_policy/frozen.json')==frozen['policy_freeze_sha256']
  source=row['source'].removeprefix('public/pixie/');source=str(Path(source.replace('/data/','/gt/')).with_suffix('.json')).replace('\\','/')
  candidates=[RESEARCH/'region_v43/answers'/(row['id']+'.json'),RESEARCH/'confidence_v45/answers'/(row['id']+'.json'),RESEARCH/'vision_v46_eval/answers'/(row['id']+'.json'),answers/(row['id']+'.json')];answer=next((p for p in candidates if p.exists()),None)
  if answer is None:
   answer=candidates[-1]
   with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{source}',timeout=60) as response:blob=response.read(200_000)
   assert hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()==index[source]['sha'];answer.write_bytes(blob)
  gt=read(answer);answer_records.append(dict(id=row['id'],source=source,sha256=sha(answer),local_path=answer.relative_to(RESEARCH).as_posix()));rotation=cv2.Rodrigues(np.array(gt['rvec']))[0];translation=np.array(gt['tvec']);intrinsic=np.array(row['intrinsic'])
  if row['model'] not in meshes:
   vertices=np.array(trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{row["model"]}/{row["model"]}.obj',force='mesh',process=False).vertices);meshes[row['model']]=vertices[::max(1,len(vertices)//2500)]
  vertices=meshes[row['model']]
  def project(R,t):
   camera=vertices@R.T+t;uv=camera@intrinsic.T;return uv[:,:2]/uv[:,2:],camera[:,2]>0
  truth_uv,valid=project(rotation,translation);truth=np.r_[truth_uv[valid].min(0),truth_uv[valid].max(0)];record=dict(id=row['id'],scope=row['scope'],model=row['model'],best_proposal_iou=max([overlap(b,truth) for b in row['candidates']] or [0.]))
  for method in ['v47','v48']:
   box=row[method+'_bbox'];pose=row[method+'_pose'];scores=row['v47_scores'] if method=='v47' else row['v48_probabilities'];top=int(np.argmax(scores)) if scores else None
   metric=dict(iou=overlap(box,truth),abstained=box is None,pose_success=False,pixel_success=False,top_iou=overlap(None if top is None else row['candidates'][top],truth))
   if pose is not None:
    pose=np.array(pose);angle=float(np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3]@rotation.T)-1)/2,-1,1))));distance=float(np.linalg.norm(pose[:3,3]-translation)/row['diameter']);predicted,visible=project(pose[:3,:3],pose[:3,3]);error=float(np.linalg.norm(predicted-truth_uv,axis=1).mean()) if (visible&valid).all() else None;metric.update(rotation=angle,translation=distance,pose_success=angle<=10 and distance<=.1,pixel_success=error is not None and error<=5)
   record[method]=metric
  records.append(record);image=np.array(Image.open(RESEARCH/row['image']).convert('RGB'))
  for box,color in [(truth,(20,220,60)),(row['v47_bbox'],(240,70,70)),(row['v48_bbox'],(20,180,255))]:
   if box is not None:cv2.rectangle(image,tuple(np.round(box[:2]).astype(int)),tuple(np.round(box[2:]).astype(int)),color,2)
  tile=Image.fromarray(image).resize((384,256));draw=ImageDraw.Draw(tile);draw.rectangle((0,0,384,36),fill='white');draw.text((3,2),row['id'],fill='black');draw.text((3,17),f'ROI {record["v47"]["iou"]:.2f} -> {record["v48"]["iou"]:.2f}; pose {int(record["v48"]["pose_success"])}',fill='black');tiles.setdefault(row['scope'],[]).append(tile)
 def summarize(selected):
  result={}
  for method in ['v47','v48']:
   values=[r[method] for r in selected];result[method]=dict(count=len(values),mean_iou=float(np.mean([v['iou'] for v in values])),correct=sum(v['iou']>=.5 for v in values),wrong_accepted=sum(not v['abstained'] and v['iou']<.5 for v in values),abstained=sum(v['abstained'] for v in values),pose_success=sum(v['pose_success'] for v in values),pixel_success=sum(v['pixel_success'] for v in values),top_correct=sum(v['top_iou']>=.5 for v in values))
  return result
 summary={scope:summarize([r for r in records if scope=='all80' or r['scope']==scope]) for scope in ['previous64','fresh16_v48','all80']};parent=read(RESEARCH/'parts_v47_scene/comparison.json')['summary']['all']['v47']
 for field in ['count','correct','wrong_accepted','abstained','pose_success','pixel_success','top_correct']:assert summary['previous64']['v47'][field]==parent[field]
 assert np.isclose(summary['previous64']['v47']['mean_iou'],parent['mean_iou'])
 per_model={scope:{key:summarize([r for r in records if r['scope']==scope and r['model']==key]) for key in sorted(meshes)} for scope in ['previous64','fresh16_v48']}
 write(EVALROOT/'answers-used.json',answer_records);write(EVALROOT/'comparison.json',dict(summary=summary,per_model=per_model,rows=records,baseline_metrics_reproduced=True,previous64_is_regression=True,fresh16_new_images=True,fresh16_new_products=False,fresh16_new_source=False,independent_capture_sessions_verified=False,training_or_retuning_from_answers=False,assembly_error_detection_measured=False,app_applied=False))
 previews=EVALROOT/'previews';previews.mkdir(exist_ok=True)
 for scope,images in tiles.items():
  for start in range(0,len(images),16):
   sheet=Image.new('RGB',(1536,1024),'white')
   for j,tile in enumerate(images[start:start+16]):sheet.paste(tile,((j%4)*384,(j//4)*256))
   sheet.save(previews/f'{scope}-{start//16+1}.png')
 print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
