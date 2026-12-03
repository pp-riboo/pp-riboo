"""Read evaluation answers only after fixed inference; never tune from these metrics."""
from spatial import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime,trimesh
from PIL import ImageDraw

def main():
 lock=read(OUT/'predictions-frozen.json')
 for p,h in lock['files'].items():assert sha(OUT/p)==h
 rows=read(OUT/'predictions.json')['rows'];old={r['id']:r for r in read(ROOT/'target_metric/predictions.json')['rows']};foreground={r['id']:r for r in read(ROOT/'predictions.json')['rows']};records=[];tiles=[]
 for row in rows:
  gt=read(ROOT/'answers'/(row['id']+'.json'));R=cv2.Rodrigues(np.array(gt['rvec']))[0];t=np.array(gt['tvec']);K=np.array(row['intrinsic']);mesh=trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{row["model"]}/{row["model"]}.obj',force='mesh',process=False);v=np.array(mesh.vertices);v=v[::max(1,len(v)//2500)]
  def project(rot,trans):
   q=v@rot.T+trans;p=q@K.T;return p[:,:2]/p[:,2:],q[:,2]>0
  truth_uv,valid=project(R,t);truth=np.r_[truth_uv[valid].min(0),truth_uv[valid].max(0)]
  def metrics(r):
   box=r['new_bbox'];p=r['new_pose'];iou=overlap(box,truth)
   if p is None:return dict(bbox_iou=iou,success=False,pixel_success=False,abstained=True,rotation=None,translation=None,reprojection=None)
   p=np.array(p);angle=float(np.degrees(np.arccos(np.clip((np.trace(p[:3,:3]@R.T)-1)/2,-1,1))));translation=float(np.linalg.norm(p[:3,3]-t)/row['diameter']);uv,visible=project(p[:3,:3],p[:3,3]);reprojection=float(np.linalg.norm(uv-truth_uv,axis=1).mean()) if (visible&valid).all() else None
   return dict(bbox_iou=iou,success=angle<=10 and translation<=.1,pixel_success=reprojection is not None and reprojection<=5,abstained=False,rotation=angle,translation=translation,reprojection=reprojection)
  methods=dict(v43_foreground=metrics(foreground[row['id']]),v43_metric=metrics(old[row['id']]),v44=metrics(row));best=max([overlap(p['box'],truth) for p in row['candidates']] or [0.]);records.append(dict(id=row['id'],model=row['model'],scope=row['scope'],**methods,best_candidate_iou=best))
  image=np.array(Image.open(RESEARCH/row['image']).convert('RGB'));boxes=[(truth,(20,220,60)),(old[row['id']]['new_bbox'],(240,70,70)),(row['new_bbox'],(20,180,255))]
  for box,color in boxes:
   if box is not None:cv2.rectangle(image,tuple(np.round(box[:2]).astype(int)),tuple(np.round(box[2:]).astype(int)),color,2)
  tile=Image.fromarray(image).resize((384,256));draw=ImageDraw.Draw(tile);draw.rectangle((0,0,384,36),fill='white');draw.text((3,2),row['id'],fill='black');draw.text((3,17),f'ROI {methods["v43_metric"]["bbox_iou"]:.2f} -> {methods["v44"]["bbox_iou"]:.2f}; pose {int(methods["v44"]["success"])}',fill='black');tiles.append(tile)
 summary={}
 for scope in ['previous16','new_frames_same_models','all']:
  rr=[r for r in records if scope=='all' or r['scope']==scope];summary[scope]={}
  for method in ['v43_foreground','v43_metric','v44']:
   mm=[r[method] for r in rr];summary[scope][method]=dict(count=len(mm),bbox_iou_mean=float(np.mean([m['bbox_iou'] for m in mm])),bbox_iou_median=float(np.median([m['bbox_iou'] for m in mm])),correct_region=sum(m['bbox_iou']>=.5 for m in mm),pose_success=sum(m['success'] for m in mm),pixel_success=sum(m['pixel_success'] for m in mm),abstained=sum(m['abstained'] for m in mm))
 diagnosis=dict(good_candidates=sum(r['best_candidate_iou']>=.5 for r in records),selected_good=sum(r['v44']['bbox_iou']>=.5 for r in records),good_but_rejected=sum(r['best_candidate_iou']>=.5 and r['v44']['abstained'] for r in records),good_but_wrong_selected=sum(r['best_candidate_iou']>=.5 and not r['v44']['abstained'] and r['v44']['bbox_iou']<.5 for r in records),no_good_candidate=sum(r['best_candidate_iou']<.5 for r in records))
 write(OUT/'comparison.json',dict(summary=summary,diagnosis=diagnosis,rows=records,evaluation_reused=True,new_independent_test=False,model_or_threshold_retuned=False,assembly_error_measured=False,app_applied=False))
 (OUT/'previews').mkdir(exist_ok=True)
 for start,name in [(0,'previous16'),(16,'new16')]:
  sheet=Image.new('RGB',(1536,1024),'white')
  for j,tile in enumerate(tiles[start:start+16]):sheet.paste(tile,((j%4)*384,(j//4)*256))
  sheet.save(OUT/'previews'/(name+'-comparison.png'))
 print(json.dumps(dict(summary=summary,diagnosis=diagnosis)),flush=True)
if __name__=='__main__':main()
