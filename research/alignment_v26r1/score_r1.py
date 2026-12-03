from utils_r1 import *
from metrics22 import assess_pose,summary
from geometry21 import normalized_mesh
from pipeline23 import pose_output

def main():
 assert not(ROOT/'results/metrics.json').exists();complete=read(ROOT/'results/test-complete.json');assert complete['predictions_sha256']==sha(ROOT/'results/test-predictions.json');rows=read(ROOT/'results/test-predictions.json');masks=torch.load(ROOT/'cache/test-masks.pt',weights_only=True);per=read(V26/'results/per-image-metrics.json');old={r['path']:r for r in per['v26']};prior={r['path']:r for r in read(V26/'results/candidate-diagnostics.json')['rows']};per['v26r1']=[];last=None;diagnostic=[]
 for r,mm in zip(rows,masks):
  folder=(V20/r['path']).parent.parent;added=r['raw']['candidates'][r['raw']['recovery']['original_candidates']:];need=not r['unchanged_selection'] or (not prior[r['path']]['has_correct_candidate'] and bool(added))
  if need and last!=r['sequence']:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=r['sequence']
  if r['unchanged_selection']:value=dict(old[r['path']])
  else:
   value=assess_pose(r['v26r1'],{'path':(V20/r['path']).relative_to(R).as_posix()},m);gt=np.array(Image.open(folder/'mask'/f'{Path(r["path"]).stem}.png').convert('L').resize((256,256),Image.Resampling.NEAREST))>0;selected=mm['selected'].numpy()>0;ranked=mm['ranked'].numpy()>0;value.update(path=r['path'],sequence=r['sequence'],benchmark=r['benchmark'],region_iou=float((selected&gt).sum()/max(1,(selected|gt).sum())),ranked_region_iou=float((ranked&gt).sum()/max(1,(ranked|gt).sum())))
  per['v26r1'].append(value);has=prior[r['path']]['has_correct_candidate']
  if not has and added:has=any(assess_pose(pose_output(r['raw']['baseline'],c),{'path':(V20/r['path']).relative_to(R).as_posix()},m)['object_precise5'] for c in added)
  diagnostic.append({'path':r['path'],'benchmark':r['benchmark'],'has_correct_candidate':has,'correct_candidate_not_selected':has and not value['object_precise5'],'no_correct_candidate':not has,'selected_correct':value['object_precise5'],'selected_wrong10':value['object_bad10'],**r['raw']['recovery']})
 metrics={v:{b:{'all':summary([r for r in a if r['benchmark']==b]),'by_sequence':{s:summary([r for r in a if r['sequence']==s]) for s in sorted({r['sequence'] for r in a if r['benchmark']==b})}} for b in ['new15','legacy18']} for v,a in per.items()};dump(ROOT/'results/per-image-metrics.json',per);dump(ROOT/'results/metrics.json',{'methods':metrics,'repeated_benchmark':True,'new_independent_real_evaluation':False,'assembly_error_labels':False});dump(ROOT/'results/candidate-diagnostics.json',{'post_freeze_diagnosis_only':True,'threshold_changed':False,'by_benchmark':{b:{k:sum(r[k] for r in diagnostic if r['benchmark']==b) for k in ['has_correct_candidate','correct_candidate_not_selected','no_correct_candidate','selected_correct','selected_wrong10','mask_mismatch','added_candidates']} for b in ['legacy18','new15']},'rows':diagnostic});print({b:metrics['v26r1'][b]['all'] for b in metrics['v26r1']},flush=True)
if __name__=='__main__':main()
