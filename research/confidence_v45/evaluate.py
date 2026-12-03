"""Post-freeze scoring only. No training or calibration follows evaluation."""
from confidence import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime,trimesh,urllib.request
from PIL import ImageDraw

def main():
 lock=read(HERE/'predictions-frozen.json')
 for p,h in lock['files'].items():assert sha(HERE/p)==h
 rows=read(HERE/'predictions.json')['rows'];tree=read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json');index={r['path']:r for r in tree['tree']};dest=HERE/'answers';dest.mkdir(exist_ok=True);records=[];tiles={};geometry={}
 for r in rows:
  if r['scope']=='previous32':gt=read(ROOT/'answers'/(r['id']+'.json'))
  else:
   source=str(Path(r['source'].replace('/data/','/gt/')).with_suffix('.json')).replace('\\','/');p=dest/(r['id']+'.json')
   if not p.exists():
    with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{source}',timeout=60) as response:b=response.read(200000)
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==index[source]['sha'];p.write_bytes(b)
   gt=read(p)
  R=cv2.Rodrigues(np.array(gt['rvec']))[0];t=np.array(gt['tvec']);K=np.array(r['intrinsic'])
  if r['model'] not in geometry:
   mesh=trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{r["model"]}/{r["model"]}.obj',force='mesh',process=False);v=np.array(mesh.vertices);geometry[r['model']]=v[::max(1,len(v)//2500)]
  v=geometry[r['model']]
  def project(rot,trans):
   q=v@rot.T+trans;p=q@K.T;return p[:,:2]/p[:,2:],q[:,2]>0
  uv,valid=project(R,t);truth=np.r_[uv[valid].min(0),uv[valid].max(0)]
  def metrics(box,pose):
   iou=overlap(box,truth)
   if pose is None:return dict(iou=iou,abstained=True,success=False,pixel_success=False,rotation=None,translation=None)
   p=np.array(pose);angle=float(np.degrees(np.arccos(np.clip((np.trace(p[:3,:3]@R.T)-1)/2,-1,1))));translation=float(np.linalg.norm(p[:3,3]-t)/r['diameter']);pred,pz=project(p[:3,:3],p[:3,3]);error=float(np.linalg.norm(pred-uv,axis=1).mean()) if (valid&pz).all() else None
   return dict(iou=iou,abstained=False,success=angle<=10 and translation<=.1,pixel_success=error is not None and error<=5,rotation=angle,translation=translation)
  a=metrics(r['baseline_bbox'],r['baseline_pose']);b=metrics(r['new_bbox'],r['new_pose']);top=overlap(r['top_bbox'],truth);records.append(dict(id=r['id'],model=r['model'],scope=r['scope'],v44=a,v45=b,top_iou=top,confidence=r['confidence']))
  im=np.array(Image.open(RESEARCH/r['image']).convert('RGB'))
  for box,color in [(truth,(20,220,60)),(r['baseline_bbox'],(240,70,70)),(r['new_bbox'],(20,180,255))]:
   if box is not None:cv2.rectangle(im,tuple(np.round(box[:2]).astype(int)),tuple(np.round(box[2:]).astype(int)),color,2)
  tile=Image.fromarray(im).resize((384,256));draw=ImageDraw.Draw(tile);draw.rectangle((0,0,384,36),fill='white');draw.text((3,2),r['id'],fill='black');draw.text((3,17),f'ROI {a["iou"]:.2f} -> {b["iou"]:.2f}; pose {int(b["success"])}',fill='black');tiles.setdefault(r['scope'],[]).append(tile)
 summary={}
 for scope in ['previous32','fresh16','all']:
  rr=[r for r in records if scope=='all' or r['scope']==scope];summary[scope]={}
  for method in ['v44','v45']:
   mm=[r[method] for r in rr];summary[scope][method]=dict(count=len(rr),mean_iou=float(np.mean([m['iou'] for m in mm])),median_iou=float(np.median([m['iou'] for m in mm])),correct=sum(m['iou']>=.5 for m in mm),wrong_accepted=sum(not m['abstained'] and m['iou']<.5 for m in mm),abstained=sum(m['abstained'] for m in mm),pose_success=sum(m['success'] for m in mm),pixel_success=sum(m['pixel_success'] for m in mm),correct_top_rejected=sum(r['top_iou']>=.5 and r[method]['abstained'] for r in rr))
 write(HERE/'comparison.json',dict(summary=summary,rows=records,ranking_changed=False,new_independent_objects=False,fresh_frames=True,retuned_from_evaluation=False,assembly_error_measured=False,app_applied=False));(HERE/'previews').mkdir(exist_ok=True)
 for scope,images in tiles.items():
  for start in range(0,len(images),16):
   sheet=Image.new('RGB',(1536,1024),'white')
   for j,tile in enumerate(images[start:start+16]):sheet.paste(tile,((j%4)*384,(j//4)*256))
   sheet.save(HERE/'previews'/f'{scope}-{start//16+1}.png')
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
