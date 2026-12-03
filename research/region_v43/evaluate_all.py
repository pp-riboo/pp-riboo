"""Evaluation answers are used only after both inference pipelines are frozen."""
from common import *
import urllib.request
from PIL import ImageDraw
def main():
 lock=read(ROOT/'predictions-frozen.json')
 for n,h in lock['files'].items():assert sha(ROOT/n)==h
 extra_lock=read(ROOT/'target_metric/predictions-frozen.json')
 for n,h in extra_lock['files'].items():assert sha(ROOT/n)==h
 extra={r['id']:r for r in read(ROOT/'target_metric/predictions.json')['rows']}
 rows=read(ROOT/'predictions.json')['rows'];tree=read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json');index={r['path']:r for r in tree['tree']};out=ROOT/'answers';out.mkdir(exist_ok=True)
 sys.path.insert(0,str(RESEARCH/'resources_v42'));import runtime,trimesh
 records=[];tiles=[]
 for r in rows:
  path=str(Path(r['source'].removeprefix('public/pixie/').replace('/data/','/gt/')).with_suffix('.json')).replace('\\','/');ref=index[path];dest=out/(r['id']+'.json')
  if not dest.exists():
   with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{path}',timeout=60) as response:b=response.read(200000)
   assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==ref['sha'];dest.write_bytes(b)
  gt=read(dest);R=cv2.Rodrigues(np.array(gt['rvec']))[0];t=np.array(gt['tvec']);K=np.array(r['intrinsic']);mesh=trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{r["model"]}/{r["model"]}.obj',force='mesh',process=False);v=np.array(mesh.vertices)[::max(1,len(mesh.vertices)//2500)]
  def project(rot,trans):
   q=v@rot.T+trans;uv=q@K.T;return uv[:,:2]/uv[:,2:],q[:,2]>0
  gtuv,positive=project(R,t);truth=np.r_[gtuv[positive].min(0),gtuv[positive].max(0)].tolist()
  def metric(p,b):
   region_iou=box_overlap(b,truth)
   if p is None:return dict(abstained=True,success=False,pixel_success=False,region_iou=region_iou,rotation=None,translation=None,reprojection=None)
   p=np.array(p);rot=float(np.degrees(np.arccos(np.clip((np.trace(p[:3,:3]@R.T)-1)/2,-1,1))));trans=float(np.linalg.norm(p[:3,3]-t)/r['diameter']);uv,pz=project(p[:3,:3],p[:3,3]);rp=float(np.linalg.norm(uv-gtuv,axis=1).mean()) if (pz&positive).all() else None
   return dict(abstained=False,success=rot<=10 and trans<=.1,pixel_success=rp is not None and rp<=5,region_iou=region_iou,rotation=rot,translation=trans,reprojection=rp)
  baseline=metric(r['baseline_pose'],r['baseline_bbox']);new=metric(r['new_pose'],r['new_bbox']);candidate=metric(extra[r['id']]['new_pose'],extra[r['id']]['new_bbox']);records.append(dict(id=r['id'],model=r['model'],scope=r['scope'],baseline=baseline,new=new,target_metric=candidate))
  a=np.array(Image.open(RESEARCH/r['image']).convert('RGB'));cv2.rectangle(a,tuple(np.round(truth[:2]).astype(int)),tuple(np.round(truth[2:]).astype(int)),(20,220,60),2)
  for b,color in [(r['baseline_bbox'],(240,70,70)),(extra[r['id']]['new_bbox'],(20,180,255))]:
   if b is not None:cv2.rectangle(a,tuple(np.round(b[:2]).astype(int)),tuple(np.round(b[2:]).astype(int)),color,2)
  tile=Image.fromarray(a).resize((384,256));d=ImageDraw.Draw(tile);d.rectangle((0,0,384,36),fill='white');d.text((3,2),r['id'],fill='black');d.text((3,17),f'ROI {baseline["region_iou"]:.2f} -> {candidate["region_iou"]:.2f}; pose {int(candidate["success"])}',fill='black');tiles.append(tile)
 summary={}
 for scope in ['previous16','new_frames_same_models','all']:
  selected=[r for r in records if scope=='all' or r['scope']==scope];summary[scope]={}
  for method in ['baseline','new','target_metric']:
   mm=[r[method] for r in selected];valid=[m for m in mm if not m['abstained']]
   summary[scope][method]=dict(count=len(mm),pose_success=sum(m['success'] for m in mm),pixel_success=sum(m['pixel_success'] for m in mm),abstained=sum(m['abstained'] for m in mm),bbox_iou_mean=float(np.mean([m['region_iou'] for m in mm])),bbox_iou_median=float(np.median([m['region_iou'] for m in mm])),median_rotation=float(np.median([m['rotation'] for m in valid])) if valid else None,median_translation=float(np.median([m['translation'] for m in valid])) if valid else None)
 write(ROOT/'comparison.json',dict(summary=summary,rows=records,model_or_policy_retuned=False,independent_new_objects=False,assembly_error_detection_measured=False,app_applied=False))
 for start,name in [(0,'previous16'),(16,'new16')]:
  sheet=Image.new('RGB',(1536,1024),'white')
  for j,tile in enumerate(tiles[start:start+16]):sheet.paste(tile,((j%4)*384,(j//4)*256))
  sheet.save(ROOT/'previews'/(name+'-comparison.png'))
 print(json.dumps(summary),flush=True)
def box_overlap(a,b):
 if a is None:return 0.
 a=np.array(a);b=np.array(b);inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod();return float(inter/max(1e-9,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))
if __name__=='__main__':main()
