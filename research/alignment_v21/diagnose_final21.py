"""Post-score descriptive diagnostics only. Never fed back into model/policy."""
from geometry21 import *
from PIL import ImageDraw
def overlay(photo,mask,color):
 out=photo.copy();ok=mask>0;out[ok]=(out[ok]*.55+np.array(color)*.45).astype('uint8');return out
def main():
 assert (ROOT/'results/metrics.json').exists();pred=read(ROOT/'results/test-predictions.json');per={r['path']:r for r in read(ROOT/'results/per-image-metrics.json')['v21']};chosen={};notes=[];panels=[]
 for r in pred:
  if r['benchmark']=='legacy18' and r['sequence'] not in chosen:chosen[r['sequence']]=r
 for seq,r in sorted(chosen.items()):
  path=OLD/r['path'];folder=path.parent.parent;photo=rgb(path);A=np.array(r['crop_matrix']);q=cv2.warpAffine(photo,A[:2],(224,224),borderValue=(238,238,238));m=normalized_mesh(folder/'mesh/gt_mesh.ply');pose=np.loadtxt(folder/'pose'/f'{path.stem}.txt');K=np.loadtxt(folder/'intrinsic'/f'{path.stem}.txt');pos=(pose[:3,3]-m['center'])/m['diameter'];_,gt,_=render(m,pose[:3,:3],pos,A@K);panel=[q,overlay(q,gt,(0,255,80))];reg=r['registration']
  if reg['accepted']:
   rr=np.array(reg['rotation_world_to_camera']);pos=-rr.T@np.array(reg['translation']);_,mask,_=render(m,rr.T,pos,np.array(r['approximate_intrinsic_crop']));panel.append(overlay(q,mask,(255,60,20)))
  else:panel.append(np.full_like(q,238))
  canvas=Image.new('RGB',(672,248),(245,245,245));canvas.paste(Image.fromarray(np.concatenate(panel,1)),(0,24));ImageDraw.Draw(canvas).text((3,4),seq+' | photo / GT green / prediction red or abstain',fill=(0,0,0));panels.append(np.array(canvas));notes.append({'sequence':seq,'selection':'first evaluated photograph, no success cherry-picking',**per[r['path']]})
 for start in range(0,len(panels),6):Image.fromarray(np.concatenate(panels[start:start+6],0)).save(ROOT/f'previews/legacy-first-frames-{start//6+1}.png')
 # Secondary precision definition was recorded before opening any test GT.
 assert (ROOT/'source/secondary-metric-plan.json').exists();by_path={r['path']:r for r in pred};values=list(per.values());summary={}
 for v in values:
  r=by_path[v['path']];folder=(OLD/r['path']).parent.parent;mask=np.array(Image.open(folder/'mask'/f'{Path(r["path"]).stem}.png').convert('L'))>0;yy,xx=np.where(mask);side=max(xx.max()-xx.min()+1,yy.max()-yy.min()+1);err=v['reprojection_mean_px224'];v['object_normalized_reprojection_px224']=float(err*224/(r['crop_matrix'][0][0]*side)) if err is not None else None;v['object_normalized_precise5']=bool(err is not None and v['object_normalized_reprojection_px224']<=5)
 for bench in ['new15','legacy18']:
  rows=[r for r in values if r['benchmark']==bench];summary[bench]={'abstained':sum(not r['pose_accepted'] for r in rows),'accepted_but_gt_reprojection_over10':sum(r['pose_accepted'] and not r['precise10'] for r in rows),'precise5':sum(r['precise5'] for r in rows),'object_normalized_precise5':sum(r['object_normalized_precise5'] for r in rows),'view_over30':sum(r['view_angle']>30 for r in rows)}
 dump(ROOT/'results/post-score-diagnosis.json',{'no_retuning':True,'rows':notes,'summary':summary,'secondary_per_image':values,'secondary_metric_plan_sha256':sha(ROOT/'source/secondary-metric-plan.json')});print(summary,flush=True)
if __name__=='__main__':main()
