from metrics21 import *
def main():
 setup();complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert not(ROOT/'results/metrics.json').exists();pred=read(ROOT/'results/test-predictions.json');old=read(OLD/'results/per-image-metrics.json');values=[];m=None;last=None
 for r in pred:
  seq=r['sequence'];folder=(OLD/r['path']).parent.parent
  if seq!=last:m=normalized_mesh(folder/'mesh/gt_mesh.ply');last=seq
  stem=Path(r['path']).stem;pose=np.loadtxt(folder/'pose'/f'{stem}.txt');K=np.loadtxt(folder/'intrinsic'/f'{stem}.txt');values.append({'path':r['path'],'sequence':seq,'benchmark':r['benchmark'],**geometry_metrics(r,pose,K,m)})
 per={'v21':values}
 for version in ['v19','v20']:
  per[version]=[{**r,'pose_accepted':False,'reprojection_mean_px224':None,'precise5':False,'precise10':False} for r in old[version]]
 summary={version:{b:{'all':summarize([r for r in records if r['benchmark']==b]),'by_sequence':{s:summarize([r for r in records if r['sequence']==s]) for s in sorted({r['sequence'] for r in records if r['benchmark']==b})}} for b in ['new15','legacy18']} for version,records in per.items()};dump(ROOT/'results/per-image-metrics.json',per);dump(ROOT/'results/metrics.json',{'methods':summary,'benchmark_note':'Both repeated: random15/300 and curated18/288. No fresh independent test.','precision_note':'Mean projected displacement of sampled mesh vertices, in224 crop pixels, GT opened only after inference. RANSAC acceptance is not correctness. v19/v20 had zero accepted SIFT; no 3D poses to score.','missing_part_recall':None,'can_advance':False});print({v:{b:r['all'] for b,r in m.items()} for v,m in summary.items()},flush=True)
if __name__=='__main__':main()
