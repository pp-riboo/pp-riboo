from utils24 import *
from audit_lineage24 import digest
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan

def main():
 lock=read(ROOT/'results/frozen.json');complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/frozen.json')==complete['frozen_sha256'];assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert sha(ROOT/'cache/test-masks.pt')==complete['masks_sha256'];assert sha(ROOT/'protocol.json')==lock['protocol_sha256']
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 for n,h in lock['dependencies'].items():assert sha(R/n)==h
 for n,h in lock['models'].items():assert sha(ROOT/'results'/n)==h
 assert read(ROOT/'results/replay-audit.json')['passed'];assert read(ROOT/'results/controlled-check.json')['passed'];assert read(ROOT/'results/blind-guard.json')['blocked_attempts']==0;assert read(ROOT/'results/server-regression.json')['passed']==37
 allowed={r['path']:r for r in read(ROOT/'source/real-records.json')};selected=read(ROOT/'source/selected.json');records=read(ROOT/'source/region-records.json');assert len(records)==480
 for r in selected:assert allowed[r['path']]['split']==r['split'] and allowed[r['path']]['sequence']==r['sequence']
 for r in records:assert sha(R/r['path'])==r['sha256'] and allowed[r['path']]['split']==r['split']
 assert {s:sum(r['split']==s for r in records) for s in ['train','dev']}=={'train':400,'dev':80};assert {r['path'] for r in read(V23/'source/selected.json')}<={r['path'] for r in selected}
 for v in [20,21,22,23]:
  release=read(R/f'alignment_v{v}/results/release-verification.json');assert digest(R.parent/release['path'])==release['sha256']
 previous={r['path']:r for r in read(V23/'results/test-predictions.json')};rows=read(ROOT/'results/test-predictions.json');assert len(rows)==588
 for r in rows:assert r['sha256']==previous[r['path']]['sha256']==sha(V20/r['path']);assert not r['v24']['can_advance']
 models={}
 for name,source,parent in [('detector','train_detector24.py',V20/'results/detector.pt'),('region','train_regions24.py',V23/'results/region.pt')]:
  ck=torch.load(ROOT/f'results/{name}.pt',weights_only=True,map_location='cpu');old=torch.load(parent,weights_only=True,map_location='cpu')['state'];changed=[k for k in ck['state'] if not torch.equal(ck['state'][k],old[k])];assert len(changed)>0;assert set(changed)==set(ck['changed_tensors']);meta=read(ROOT/f'results/{name}-training.json');assert meta['checkpoint_sha256']==sha(ROOT/f'results/{name}.pt');assert meta.get('training_source_sha256',meta.get('source_sha256'))==sha(ROOT/source);assert meta['initial_checkpoint_sha256']==sha(parent);models[name]={'changed_tensors':len(changed),'backbone_changed_tensors':sum(k.startswith(('stem','layer')) for k in changed),'selected_epoch':ck['epoch']}
 syn=read(ROOT/'results/synthetic-complete.json');assert sha(ROOT/'results/synthetic-predictions.json')==syn['predictions_sha256'];assert sha(ROOT/'cache/synthetic-masks.pt')==syn['masks_sha256'];assert syn['count']==32 and not syn['truth_used_in_inference'];assert read(ROOT/'results/synthetic-design.json')['generated_after_model_freeze'];status=read(ROOT/'results/model-status.json');assert status['v24_training_complete'] and not status['v24_api_registered'] and not status['automatic_approval'];checked=0
 for p in ROOT.rglob('*'):
  if p.is_file() and not any(x in p.relative_to(ROOT).parts for x in ['cache','previews','synthetic','__pycache__']) and p.suffix in ['.py','.json','.pt']:privacy_scan(p.relative_to(ROOT).as_posix(),p.read_bytes());checked+=1
 for p in [R.parent/'docs/training-lineage-v24.md',R.parent/'docs/consolidation-v24.md']:privacy_scan(p.name,p.read_bytes());checked+=1
 dump(ROOT/'results/verification.json',{'passed':True,'models':models,'test_gt_access_attempts':0,'baseline_archives_unchanged':True,'same_real_photos':588,'synthetic_cases':32,'server_tests_passed':37,'privacy_files_scanned':checked,'known_local_identifier_matches':0,'uploads':False,'can_advance':False});print('v24 lineage/training/replay/privacy verification passed',flush=True)
if __name__=='__main__':main()
