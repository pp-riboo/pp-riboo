"""Post-score diagnosis only. Never changes model weights or decision thresholds."""
from utils25 import *
from pipeline23 import pose_output
from geometry21 import normalized_mesh
from metrics21 import geometry_metrics

def main():
 complete=read(ROOT/'results/test-complete.json');assert complete['predictions_sha256']==sha(ROOT/'results/test-predictions.json');assert (ROOT/'results/metrics.json').exists()
 runs={'v23':V23,'v24':V24,'v25':ROOT};data={v:{r['path']:r for r in read(folder/'results/test-predictions.json')} for v,folder in runs.items()};policies={v:read(folder/'results/frozen.json')['policy'] for v,folder in runs.items()}
 per=read(ROOT/'results/per-image-metrics.json');metrics={v:{r['path']:r for r in rows} for v,rows in per.items()};out={v:[] for v in runs};last=None
 for row in data['v25'].values():
  folder=(V20/row['path']).parent.parent;stem=Path(row['path']).stem
  if row['sequence']!=last:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=row['sequence']
  pose=np.loadtxt(folder/'pose'/f'{stem}.txt');K=np.loadtxt(folder/'intrinsic'/f'{stem}.txt');mask=np.array(Image.open(folder/'mask'/f'{stem}.png').convert('L'))>0;yy,xx=np.where(mask);side=max(xx.max()-xx.min()+1,yy.max()-yy.min()+1)
  for version in runs:
   raw=data[version][row['path']]['raw'];policy=policies[version];correct=[]
   for c in raw['candidates']:
    p=pose_output(raw['baseline'],c);g=geometry_metrics(p,pose,K,m);error=g['reprojection_mean_px224']*224/(p['crop_matrix'][0][0]*side)
    if error<=5:correct.append(c)
   eligible=[c for c in correct if c['frame_fraction']>=policy['min_frame'] and c['positive_fraction']>=.99];above=[c for c in eligible if c['support_score']>=policy['threshold']];chosen=metrics[version][row['path']]['object_precise5']
   out[version].append({'path':row['path'],'benchmark':row['benchmark'],'sequence':row['sequence'],'has_correct_candidate':bool(correct),'has_eligible_correct_candidate':bool(eligible),'has_above_threshold_correct_candidate':bool(above),'correct_blocked_by_geometry_gate':bool(correct) and not eligible,'correct_blocked_by_score':bool(eligible) and not above,'above_threshold_correct_not_selected':bool(above) and not chosen,'selected_correct':chosen,'eligible_correct_max_score':max((c['support_score'] for c in eligible),default=None)})
 summary={v:{b:{k:sum(r[k] for r in rows if r['benchmark']==b) for k in ['has_correct_candidate','has_eligible_correct_candidate','has_above_threshold_correct_candidate','correct_blocked_by_geometry_gate','correct_blocked_by_score','above_threshold_correct_not_selected','selected_correct']} for b in ['legacy18','new15']} for v,rows in out.items()}
 for b in ['legacy18','new15']:assert summary['v25'][b]['has_correct_candidate']==read(ROOT/'results/candidate-diagnostics.json')['by_benchmark'][b]['has_correct_candidate']
 dump(ROOT/'results/selection-diagnosis.json',{'post_score_only':True,'query_ground_truth_read_for_post_score_analysis':True,'used_for_training_or_threshold_selection':False,'thresholds_unchanged':True,'policies':policies,'summary':summary,'rows':out});print(summary)

if __name__=='__main__':main()
