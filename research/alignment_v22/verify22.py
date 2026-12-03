from utils22 import *
import zipfile
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan
def main():
 setup();lock=read(ROOT/'results/frozen.json');complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/frozen.json')==complete['frozen_sha256'];assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert sha(ROOT/'cache/test-masks.pt')==complete['masks_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 assert sha(ROOT/'source/dependency-lock.json')==lock['dependency_lock_sha256'];dep=read(ROOT/'source/dependency-lock.json')
 for n,h in dep['vendor'].items():assert sha(ROOT/n)==h
 for n,h in dep['v21_sources'].items():assert sha(V21/n)==h
 for n,h in dep['v20_sources'].items():assert sha(V20/n)==h
 assert sha(V21/'results/local.pt')==dep['v21_local_sha256'];assert sha(ROOT/'weights/sam_vit_b_01ec64.pth')==dep['sam_sha256'];assert read(ROOT/'results/data-audit.json')['passed'];assert read(ROOT/'results/blind-guard.json')['blocked_attempts']==0;assert read(ROOT/'results/geometry-check.json')['passed']
 changes={}
 for name in ['ranker','verifier']:
  ck=torch.load(ROOT/f'results/{name}.pt',weights_only=True,map_location='cpu');meta=read(ROOT/f'results/{name}-training.json');assert meta['epochs']==16;assert sha(ROOT/('train_rank22.py' if name=='ranker' else 'train_verifier22.py'))==meta['source_sha256'];assert len(ck['changed_tensors'])>40;changes[name]={'selected_epoch':ck['epoch'],'changed_tensors':len(ck['changed_tensors']),'parameters':meta['parameters']}
 pred=read(ROOT/'results/test-predictions.json');baseline={r['path']:r for r in read(V21/'results/test-predictions.json')};assert len(pred)==588
 for r in pred:assert sha(V20/r['path'])==r['sha256']==baseline[r['path']]['sha256'];assert not r['v22']['can_advance']
 per=read(ROOT/'results/per-image-metrics.json');previous={r['path']:r for r in read(V21/'results/post-score-diagnosis.json')['secondary_per_image']}
 for r in per['v21']:
  old=previous[r['path']];assert abs(r['view_angle']-old['view_angle'])<1e-6;assert r['object_precise5']==old['object_normalized_precise5']
 for version in ['20','21']:
  release=read(R/f'alignment_v{version}/results/release-verification.json');assert sha(R.parent/release['path'])==release['sha256']
 rng=np.random.default_rng(20261129);uncertainty={}
 for b in ['new15','legacy18']:
  old={r['path']:r for r in per['v21'] if r['benchmark']==b};new={r['path']:r for r in per['v22'] if r['benchmark']==b};seqs=sorted({r['sequence'] for r in old.values()});uncertainty[b]={}
  for key in ['object_precise5','object_bad10','region_iou']:
   d=np.array([np.mean([float(new[p][key])-float(v[key]) for p,v in old.items() if v['sequence']==s]) for s in seqs]);draw=d[rng.integers(0,len(d),(5000,len(d)))].mean(1);uncertainty[b][key]={'v22_minus_v21':float(d.mean()),'bootstrap95':np.quantile(draw,[.025,.975]).tolist()}
 scanned=0
 for p in ROOT.rglob('*'):
  if not p.is_file() or any(part in ['public','cache','previews','__pycache__'] for part in p.relative_to(ROOT).parts):continue
  if p.suffix in ['.py','.json','.pt','.pth','.md']:privacy_scan(p.relative_to(ROOT).as_posix(),p.read_bytes());scanned+=1
 dump(ROOT/'results/verification.json',{'passed':True,'models':changes,'epochs_total':32,'baseline_replay_equal':True,'baseline_archives_unchanged':True,'all588_photo_hashes_equal':True,'inference_sources_and_dependencies_locked':True,'test_gt_access_attempts':0,'known_local_identifier_matches':0,'privacy_files_scanned':scanned,'uncertainty':uncertainty,'can_advance':False,'uploads':False});print('Final verification passed',changes,flush=True)
if __name__=='__main__':main()
