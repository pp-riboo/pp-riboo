from utils21 import *
import zlib,zipfile
sys.path.insert(0,str(R/'alignment_v19'))
from package19 import privacy_scan
def main():
 setup();lock=read(ROOT/'results/frozen.json');complete=read(ROOT/'results/test-complete.json');assert sha(ROOT/'results/frozen.json')==complete['frozen_sha256'];assert sha(ROOT/'results/test-predictions.json')==complete['predictions_sha256'];assert sha(ROOT/'results/local.pt')==lock['checkpoint_sha256']
 secondary=read(ROOT/'source/secondary-metric-lock.json');assert secondary['plan_sha256']==sha(ROOT/'source/secondary-metric-plan.json')==read(ROOT/'results/post-score-diagnosis.json')['secondary_metric_plan_sha256'];assert not secondary['test_predictions_complete_at_registration'] and not secondary['test_scoring_done_at_registration'];assert secondary['test_started_sha256']==sha(ROOT/'results/test-start.json')
 for n,h in lock['sources'].items():assert sha(ROOT/n)==h
 assert sha(OLD/'results/selection-before-external.json')==lock['baseline_lock_sha256'];assert sha(OLD/'results/external-predictions.json')==lock['v20_predictions_sha256'];assert sha(ROOT/'source/training-camera.json')==lock['training_camera_sha256'];assert read(ROOT/'results/blind-guard.json')['blocked_attempts']==0
 data=read(ROOT/'source/acquisition.json')['records'];roles=read(OLD/'development-records.json');train={r['sequence'] for r in roles if r['split']=='train'};dev={r['sequence'] for r in roles if r['split']=='dev'};pred=read(ROOT/'results/test-predictions.json');test={r['sequence'] for r in pred};assert not train&dev and not train&test and not dev&test;assert len(pred)==588;assert all(not r['can_advance'] for r in pred)
 for r in data:
  b=(ROOT/r['path']).read_bytes();assert len(b)==r['size'] and zlib.crc32(b)&0xffffffff==r['crc'] and hashlib.sha256(b).hexdigest()==r['sha256'];assert r['sequence'] in train|dev
 baseline_photos={r['path']:r['sha256'] for r in read(OLD/'results/external-predictions.json')['v20']}
 for r in pred:assert sha(OLD/r['path'])==r['sha256']==baseline_photos[r['path']]
 for name,h in read(OLD/'results/selection-before-external.json')['checkpoints'].items():assert sha(OLD/'results'/name)==h
 for name,h in read(OLD/'results/selection-before-external.json')['v19_checkpoints'].items():assert sha(R/'alignment_v19/results'/name)==h
 oldlock=read(OLD/'results/external-start.json')
 for name,h in oldlock['sources'].items():assert sha(OLD/name)==h
 for name,h in oldlock['v19_sources'].items():assert sha(R/'alignment_v19'/name)==h
 for version in ['19','20']:
  release=read(R/f'alignment_v{version}/results/release-verification.json');assert sha(R.parent/release['path'])==release['sha256']
 history=read(ROOT/'results/training-history.json');assert len(history)==24;ck=torch.load(ROOT/'results/local.pt',weights_only=True,map_location='cpu');assert ck['epoch']==max(history,key=lambda r:r['development']['near']['pck8'])['epoch'];assert len([k for k in ck['changed_tensors'] if not k.startswith('head')])>20
 per=read(ROOT/'results/per-image-metrics.json');uncertainty={};rng=np.random.default_rng(20261129)
 for bench in ['new15','legacy18']:
  uncertainty[bench]={}
  for baseline in ['v19','v20']:
   aa={r['path']:r for r in per[baseline] if r['benchmark']==bench};bb={r['path']:r for r in per['v21'] if r['benchmark']==bench};assert aa.keys()==bb.keys();seqs=sorted({r['sequence'] for r in aa.values()});d=np.array([np.mean([int(bb[p]['view_angle']<=30)-int(a['view_angle']<=30) for p,a in aa.items() if a['sequence']==s]) for s in seqs]);draw=d[rng.integers(0,len(d),(5000,len(d)))].mean(1);uncertainty[bench][baseline]={'paired_object_within30_rate_delta':float(d.mean()),'bootstrap95':np.quantile(draw,[.025,.975]).tolist()}
 scanned=[]
 for p in ROOT.rglob('*'):
  if not p.is_file() or any(part in ['public','cache','previews','__pycache__'] for part in p.relative_to(ROOT).parts):continue
  if p.suffix in ['.py','.json','.pt','.md']:privacy_scan(p.relative_to(ROOT).as_posix(),p.read_bytes());scanned.append(p.relative_to(ROOT).as_posix())
 result={'passed':True,'depth_files_crc_sha_verified':len(data),'train_dev_test_object_counts':[len(train),len(dev),len(test)],'object_overlap':0,'epochs':24,'selected_epoch':ck['epoch'],'changed_tensors':len(ck['changed_tensors']),'changed_non_head_tensors':len([k for k in ck['changed_tensors'] if not k.startswith('head')]),'blind_gt_attempts':0,'can_advance_count':0,'immutable_baselines_verified':True,'frozen_sources_verified':True,'known_local_identifier_matches':0,'privacy_files_scanned':len(scanned),'uncertainty':uncertainty,'uploads':False};dump(ROOT/'results/verification.json',result);print(result,flush=True)
if __name__=='__main__':main()
