from utils26 import *
from metrics22 import assess_pose,summary
from geometry21 import normalized_mesh
from pipeline23 import pose_output

def main():
 assert not(ROOT/'results/metrics.json').exists();complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert sha(ROOT/'cache/test-masks.pt')==complete['masks_sha256'];rows=read(ROOT/'results/test-predictions.json');masks=torch.load(ROOT/'cache/test-masks.pt',weights_only=True);old=read(V25/'results/per-image-metrics.json');per={v:old[v] for v in ['v23','v24','v25']};per['v26']=[];last=None
 diagnostic=[]
 assert len(rows)==len(masks)==588
 assert {r['path'] for r in rows}=={r['path'] for r in per['v23']}=={r['path'] for r in per['v24']}
 for r,mm in zip(rows,masks):
  folder=(V20/r['path']).parent.parent
  if r['sequence']!=last:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=r['sequence']
  value=assess_pose(r['v26'],{'path':(V20/r['path']).relative_to(R).as_posix()},m);gt=np.array(Image.open(folder/'mask'/f'{Path(r["path"]).stem}.png').convert('L').resize((256,256),Image.Resampling.NEAREST))>0;selected=mm['selected'].numpy()>0;ranked=mm['ranked'].numpy()>0;value.update(path=r['path'],sequence=r['sequence'],benchmark=r['benchmark'],region_iou=float((selected&gt).sum()/max(1,(selected|gt).sum())),ranked_region_iou=float((ranked&gt).sum()/max(1,(ranked|gt).sum())));per['v26'].append(value)
  candidates=[assess_pose(pose_output(r['raw']['baseline'],c),{'path':(V20/r['path']).relative_to(R).as_posix()},m) for c in r['raw']['candidates']];has_good=any(c['object_precise5'] for c in candidates);diagnostic.append({'path':r['path'],'benchmark':r['benchmark'],'sequence':r['sequence'],'candidates':len(candidates),'has_correct_candidate':has_good,'correct_candidate_not_selected':has_good and not value['object_precise5'],'no_correct_candidate':not has_good,'selected_correct':value['object_precise5'],'selected_wrong10':value['object_bad10']})
 metrics={v:{b:{'all':summary([r for r in a if r['benchmark']==b]),'by_sequence':{s:summary([r for r in a if r['sequence']==s]) for s in sorted({r['sequence'] for r in a if r['benchmark']==b})}} for b in ['new15','legacy18']} for v,a in per.items()};dump(ROOT/'results/per-image-metrics.json',per);dump(ROOT/'results/metrics.json',{'methods':metrics,'repeated_benchmark':True,'new_independent_real_evaluation':False,'assembly_error_labels':False});print({b:metrics['v26'][b]['all'] for b in metrics['v26']},flush=True)
 dump(ROOT/'results/candidate-diagnostics.json',{'post_freeze_diagnosis_only':True,'threshold_changed':False,'by_benchmark':{b:{k:sum(r[k] for r in diagnostic if r['benchmark']==b) for k in ['has_correct_candidate','correct_candidate_not_selected','no_correct_candidate','selected_correct','selected_wrong10']} for b in ['legacy18','new15']},'rows':diagnostic})
if __name__=='__main__':main()
