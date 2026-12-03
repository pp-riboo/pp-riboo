from metrics22 import *
from geometry21 import normalized_mesh
def main():
 setup();assert not(ROOT/'results/metrics.json').exists();complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert sha(ROOT/'cache/test-masks.pt')==complete['masks_sha256'];pred=read(ROOT/'results/test-predictions.json');masks=torch.load(ROOT/'cache/test-masks.pt',weights_only=True);base21={r['path']:r for r in read(V21/'results/test-predictions.json')};base20={r['path']:r for r in read(V20/'results/per-image-metrics.json')['v20']};per={k:[] for k in ['v20','v21','v21_whole_gate','v22']};last=None
 for i,r in enumerate(pred):
  folder=(V20/r['path']).parent.parent
  if last!=r['sequence']:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=r['sequence']
  gt=np.array(Image.open(folder/'mask'/f'{Path(r["path"]).stem}.png').convert('L').resize((256,256),Image.Resampling.NEAREST))>0;row={'path':str((V20/r['path']).relative_to(R)).replace('\\','/')}
  for method in per:
   if method=='v20':value={k:base20[r['path']][k] for k in ['view_angle','rotation_error']};value.update(pose_accepted=False,object_error_px224=None,object_precise5=False,object_bad10=False,reprojection_mean_px224=None,precise5=False,precise10=False)
   else:value=assess_pose(base21[r['path']] if method=='v21' else r[method],row,m)
   mask=masks[i]['selected' if method=='v22' else 'baseline'].numpy()>0;top=masks[i]['ranked'].numpy()>0;value.update(path=r['path'],sequence=r['sequence'],benchmark=r['benchmark'],region_iou=float((mask&gt).sum()/max(1,(mask|gt).sum())),ranked_region_iou=float((top&gt).sum()/max(1,(top|gt).sum())));per[method].append(value)
 results={method:{bench:{'all':summary([r for r in rows if r['benchmark']==bench]),'by_sequence':{s:summary([r for r in rows if r['sequence']==s]) for s in sorted({r['sequence'] for r in rows if r['benchmark']==bench})}} for bench in ['new15','legacy18']} for method,rows in per.items()};dump(ROOT/'results/per-image-metrics.json',per);dump(ROOT/'results/metrics.json',{'methods':results,'benchmarks':'Repeated same300 random/288 curated, no fresh independent test.','region':'Selected proposal mask; v20/v21 largest predicted component, not original all-components mask metric.','scope':'Supplied normal mesh. No assembly-error labels, automatic approvals false.','rejected_direction':'Coarse direction falls back to saved v21, never claimed accepted pose.','missing_recall':None});print({k:{b:v['all'] for b,v in m.items()} for k,m in results.items()},flush=True)
if __name__=='__main__':main()
