from utils23 import *
from metrics22 import assess_pose,summary
from geometry21 import normalized_mesh
def main():
 assert not(ROOT/'results/metrics.json').exists();complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert sha(ROOT/'cache/test-masks.pt')==complete['masks_sha256'];rows=read(ROOT/'results/test-predictions.json');masks=torch.load(ROOT/'cache/test-masks.pt',weights_only=True);old=read(V22/'results/per-image-metrics.json');per={v:old[v] for v in ['v20','v21','v22']};per['v23']=[];per['v23_old_whole_gate']=[];last=None
 for r,mm in zip(rows,masks):
  folder=(V20/r['path']).parent.parent
  if r['sequence']!=last:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=r['sequence']
  value=assess_pose(r['v23'],{'path':(V20/r['path']).relative_to(R).as_posix()},m);gt=np.array(Image.open(folder/'mask'/f'{Path(r["path"]).stem}.png').convert('L').resize((256,256),Image.Resampling.NEAREST))>0;selected=mm['selected'].numpy()>0;ranked=mm['ranked'].numpy()>0;value.update(path=r['path'],sequence=r['sequence'],benchmark=r['benchmark'],region_iou=float((selected&gt).sum()/max(1,(selected|gt).sum())),ranked_region_iou=float((ranked&gt).sum()/max(1,(ranked|gt).sum())));per['v23'].append(value)
  value2=assess_pose(r['v23_old_whole_gate'],{'path':(V20/r['path']).relative_to(R).as_posix()},m);ma=mm['ablation'].numpy()>0;value2.update(path=r['path'],sequence=r['sequence'],benchmark=r['benchmark'],region_iou=float((ma&gt).sum()/max(1,(ma|gt).sum())),ranked_region_iou=value['ranked_region_iou']);per['v23_old_whole_gate'].append(value2)
 metrics={v:{b:{'all':summary([r for r in a if r['benchmark']==b]),'by_sequence':{s:summary([r for r in a if r['sequence']==s]) for s in sorted({r['sequence'] for r in a if r['benchmark']==b})}} for b in ['new15','legacy18']} for v,a in per.items()};dump(ROOT/'results/per-image-metrics.json',per);dump(ROOT/'results/metrics.json',{'methods':metrics,'repeated_benchmark':True,'new_independent_evaluation':False,'assembly_error_labels':False});print({b:metrics['v23'][b]['all'] for b in metrics['v23']},flush=True)
if __name__=='__main__':main()
