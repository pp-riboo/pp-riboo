"""Evaluate only after CNN, policy and inference are frozen."""
from runtime46 import *
sys.path.insert(0,str(RESEARCH/'resources_v42'))
import runtime,trimesh,urllib.request
from PIL import ImageDraw

def main():
 for p,h in read(HERE/'predictions-frozen.json')['files'].items():assert sha(HERE/p)==h
 rows=read(HERE/'predictions.json')['rows'];tree=read(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json');index={r['path']:r for r in tree['tree']};out=HERE/'answers';out.mkdir(exist_ok=True);meshes={};records=[];tiles={};methods=['v44','corrected_parent','finetuned']
 for r in rows:
  candidates=[ROOT/'answers'/(r['id']+'.json'),RESEARCH/'confidence_v45/answers'/(r['id']+'.json'),out/(r['id']+'.json')];p=next((p for p in candidates if p.exists()),None)
  if p is None:
   source=str(Path(r['source'].removeprefix('public/pixie/').replace('/data/','/gt/')).with_suffix('.json')).replace('\\','/');p=candidates[-1]
   with urllib.request.urlopen(f'https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/{tree["sha"]}/{source}',timeout=60) as response:b=response.read(200000)
   assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==index[source]['sha'];p.write_bytes(b)
  gt=read(p);R=cv2.Rodrigues(np.array(gt['rvec']))[0];t=np.array(gt['tvec']);K=np.array(r['intrinsic'])
  if r['model'] not in meshes:
   v=np.array(trimesh.load(RESEARCH/f'external_v18/public/pixie/dataset/{r["model"]}/{r["model"]}.obj',force='mesh',process=False).vertices);meshes[r['model']]=v[::max(1,len(v)//2500)]
  v=meshes[r['model']]
  def project(rot,trans):
   p=v@rot.T+trans;uv=p@K.T;return uv[:,:2]/uv[:,2:],p[:,2]>0
  uv,valid=project(R,t);truth=np.r_[uv[valid].min(0),uv[valid].max(0)];record=dict(id=r['id'],model=r['model'],scope=r['scope'],best_proposal_iou=max([overlap(b,truth) for b in r['candidates']] or [0.]))
  for method in methods:
   box=r[method+'_bbox'];pose=r[method+'_pose'];iou=overlap(box,truth)
   if pose is None:metric=dict(iou=iou,abstained=True,pose_success=False,pixel_success=False)
   else:
    pose=np.array(pose);angle=float(np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3]@R.T)-1)/2,-1,1))));translation=float(np.linalg.norm(pose[:3,3]-t)/r['diameter']);pred,positive=project(pose[:3,:3],pose[:3,3]);error=float(np.linalg.norm(pred-uv,axis=1).mean()) if (positive&valid).all() else None;metric=dict(iou=iou,abstained=False,pose_success=angle<=10 and translation<=.1,pixel_success=error is not None and error<=5,rotation=angle,translation=translation)
   if method!='v44':
    scores=r[method+'_scores'];top=int(np.argmax(scores)) if scores else None;metric['top_iou']=overlap(None if top is None else r['candidates'][top],truth)
   record[method]=metric
  records.append(record);im=np.array(Image.open(RESEARCH/r['image']).convert('RGB'))
  for box,color in [(truth,(20,220,60)),(r['v44_bbox'],(240,70,70)),(r['finetuned_bbox'],(20,180,255))]:
   if box is not None:cv2.rectangle(im,tuple(np.round(box[:2]).astype(int)),tuple(np.round(box[2:]).astype(int)),color,2)
  tile=Image.fromarray(im).resize((384,256));d=ImageDraw.Draw(tile);d.rectangle((0,0,384,36),fill='white');d.text((3,2),r['id'],fill='black');d.text((3,17),f'ROI {record["v44"]["iou"]:.2f} -> {record["finetuned"]["iou"]:.2f}; pose {int(record["finetuned"]["pose_success"])}',fill='black');tiles.setdefault(r['scope'],[]).append(tile)
 summary={}
 for scope in ['previous48','fresh16','all']:
  rr=[r for r in records if scope=='all' or r['scope']==scope];summary[scope]={}
  for method in methods:
   mm=[r[method] for r in rr];summary[scope][method]=dict(count=len(rr),mean_iou=float(np.mean([m['iou'] for m in mm])),correct=sum(m['iou']>=.5 for m in mm),wrong_accepted=sum(not m['abstained'] and m['iou']<.5 for m in mm),abstained=sum(m['abstained'] for m in mm),pose_success=sum(m['pose_success'] for m in mm),pixel_success=sum(m['pixel_success'] for m in mm),top_correct=None if method=='v44' else sum(m['top_iou']>=.5 for m in mm))
 write(HERE/'comparison.json',dict(summary=summary,rows=records,new_models=False,retuned_from_test=False,assembly_error_detection_measured=False,app_applied=False));(HERE/'previews').mkdir(exist_ok=True)
 for scope,images in tiles.items():
  for start in range(0,len(images),16):
   sheet=Image.new('RGB',(1536,1024),'white')
   for j,tile in enumerate(images[start:start+16]):sheet.paste(tile,((j%4)*384,(j//4)*256))
   sheet.save(HERE/'previews'/f'{scope}-{start//16+1}.png')
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
