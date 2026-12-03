"""Hashes, app preservation and identifier audit; no model or network use."""
from pathlib import Path
import json,hashlib,os
from PIL import Image
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent;PROJECT=RESEARCH.parent

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()

def main():
 checks={};selection_lock=read(HERE/'selection-frozen.json');checks['selection']=sha(HERE/'evaluation-selection.json')==selection_lock['selection_sha256'];checks['selection_script']=sha(HERE/'select.py')==selection_lock['script_sha256'];checks['tree']=sha(RESEARCH/'external_v18/source/PIXIE-dataset-tree.json')==selection_lock['tree_sha256']
 frozen=read(HERE/'predictions-frozen.json')
 for name,digest in frozen['files'].items():checks['frozen:'+name]=sha(HERE/name)==digest
 checks['candidate_freeze']=sha(RESEARCH/'target_v48/frozen.json')==frozen['model_freeze_sha256']
 checks['policy_freeze']=sha(RESEARCH/'target_v48_policy/frozen.json')==frozen['policy_freeze_sha256']
 inference=read(HERE/'inference-lock.json');checks['inference_model']=inference['model_freeze_sha256']==frozen['model_freeze_sha256'];checks['baseline_predictions']=sha(RESEARCH/'parts_v47_scene/predictions.json')==inference['old_predictions_sha256']
 acquisition=read(HERE/'eval-acquisition.json');checks['acquisition_model']=acquisition['model_freeze_sha256']==frozen['model_freeze_sha256']
 checks['acquisition_policy']=acquisition['policy_freeze_sha256']==frozen['policy_freeze_sha256'];checks['inference_policy']=inference['policy_freeze_sha256']==frozen['policy_freeze_sha256']
 selection=read(HERE/'evaluation-selection.json');checks['byte_limit']=acquisition['original_bytes']==selection['total_original_bytes']<=selection['download_cap_bytes'];checks['fresh_count']=len(acquisition['rows'])==16
 for row in acquisition['rows']:
  path=(RESEARCH/row['image']).resolve();assert path.is_relative_to(HERE.resolve());checks['image:'+row['id']]=sha(path)==row['processed_sha256']
  with Image.open(path) as image:checks['exif:'+row['id']]=not image.getexif()
 for row in read(HERE/'answers-used.json'):checks['answer:'+row['id']]=sha(RESEARCH/row['local_path'])==row['sha256']
 for name,digest in read(RESEARCH/'parts_v47_train/preserve.json').items():checks['app:'+name]=sha(PROJECT/name)==digest
 checks['baseline_reproduced']=read(HERE/'comparison.json')['baseline_metrics_reproduced'] is True
 keys=[os.environ.get(k,'').casefold() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];keys=[k for k in keys if len(k)>=2];keys=set(keys+[json.dumps(k,ensure_ascii=True)[1:-1] for k in keys]+[k.replace('\\','/') for k in keys]);hits=[];textfiles=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.json','.py','.md','.txt','.log']]
 for path in textfiles:
  if any(key in path.read_text(encoding='utf-8',errors='replace').casefold() for key in keys):hits.append(path.relative_to(HERE).as_posix())
 report=dict(checks=checks,all_checks_passed=all(checks.values()),user_identifier_files=hits,scanned_text_files=len(textfiles),app_applied=False,external_upload=False,private_photos_used=False,unrelated_files_read=False);(HERE/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');assert report['all_checks_passed'] and not hits;print(json.dumps(dict(hash_checks=len(checks),user_identifier_matches=len(hits))))

if __name__=='__main__':main()
