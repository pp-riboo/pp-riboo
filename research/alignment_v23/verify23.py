from utils23 import *
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan
def main():
 lock=read(ROOT/'results/frozen.json');complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/frozen.json')==complete['frozen_sha256'];assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert sha(ROOT/'cache/test-masks.pt')==complete['masks_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for n,h in lock['dependencies'].items():assert sha(R/n)==h
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 assert read(ROOT/'results/data-audit.json')['passed'];assert read(ROOT/'results/controlled-check.json')['passed'];assert read(ROOT/'results/blind-guard.json')['blocked_attempts']==0
 selected={r['path']:r for r in read(ROOT/'source/selected.json')}
 for filename,expected in [('region-records.json',{'train':200,'dev':80}),('pose-records.json',{'train':100,'dev':80})]:
  records=read(ROOT/'source'/filename);assert {s:sum(r['split']==s for r in records) for s in expected}==expected
  for r in records:assert r['path'] in selected and r['split']==selected[r['path']]['split'] and r['sequence']==selected[r['path']]['sequence']
 for n,h in read(V22/'results/frozen.json')['models'].items():assert sha(V22/'results'/n)==h
 for v in [20,21,22]:
  release=read(R/f'alignment_v{v}/results/release-verification.json');assert sha(R.parent/release['path'])==release['sha256']
 prior={r['path']:r for r in read(V22/'results/test-predictions.json')};rows=read(ROOT/'results/test-predictions.json');assert len(rows)==588
 for r in rows:assert r['sha256']==prior[r['path']]['sha256']==sha(V20/r['path']);assert not r['v23']['can_advance']
 models={}
 for name in ['region','pose']:
  ck=torch.load(ROOT/f'results/{name}.pt',weights_only=True,map_location='cpu');assert len(ck['changed_tensors'])==6;models[name]={'changed_tensors':len(ck['changed_tensors']),'selected_epoch':ck['epoch'],'dimension':ck['dimension']}
  meta=read(ROOT/f'results/{name}-training.json');assert meta['checkpoint_sha256']==sha(ROOT/f'results/{name}.pt');assert meta['training_source_sha256']==sha(ROOT/('train_regions23.py' if name=='region' else 'train_poses23.py'))
 checked=0
 for p in ROOT.rglob('*'):
  if not p.is_file() or any(x in p.relative_to(ROOT).parts for x in ['cache','previews','__pycache__']):continue
  if p.suffix in ['.py','.json','.pt']:privacy_scan(p.relative_to(ROOT).as_posix(),p.read_bytes());checked+=1
 dump(ROOT/'results/verification.json',{'passed':True,'model_heads':models,'backbones_frozen':True,'inference_locked_before_test':True,'test_gt_access_attempts':0,'baseline_archives_unchanged':True,'photos_byte_identical':588,'privacy_files_scanned':checked,'known_local_identifier_matches':0,'uploads':False,'can_advance':False});print('v23 frozen replay/privacy checks passed',flush=True)
if __name__=='__main__':main()
