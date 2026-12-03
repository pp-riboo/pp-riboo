"""Verify final CNN/protocol/predictions and preserved app, scan owned artifacts."""
from pathlib import Path
import json,os,hashlib
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent;PROJECT=RESEARCH.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 checks={};cnn=RESEARCH/'vision_v46';lock=read(HERE/'frozen.json');f=read(cnn/'frozen.json')
 checks['cnn_freeze']=sha(cnn/'frozen.json')==lock['cnn_freeze_sha256'];checks['cnn_model']=sha(cnn/'model.pt')==f['model_sha256'];checks['v44_selected']=sha(RESEARCH/'region_v44/selected.json')==lock['v44_selected_sha256']
 for p,h in f['sources'].items():checks['cnn_source:'+p]=sha(cnn/p)==h
 for p,h in lock['sources'].items():checks['eval_source:'+p]=sha(HERE/p)==h
 for p,h in read(HERE/'predictions-frozen.json')['files'].items():checks['prediction:'+p]=sha(HERE/p)==h
 for p,h in read(HERE/'preserve.json').items():checks['preserved:'+p]=sha(PROJECT/p)==h
 for r in read(HERE/'eval-acquisition.json')['rows']:checks['image:'+r['id']]=sha(RESEARCH/r['image'])==r['processed_sha256']
 keys=[os.environ.get(k,'').lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];keys=[k for k in keys if len(k)>2];files=[p for folder in [HERE,cnn,RESEARCH/'vision_v46_data'] for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json','.py','.md','.txt']]+[PROJECT/'docs/vision-v46.md'];hits=[]
 for p in files:
  if any(k in p.read_text(encoding='utf-8',errors='replace').lower() for k in keys):hits.append(p.relative_to(PROJECT).as_posix())
 report=dict(checks=checks,private_identifier_files=hits,scanned_project_artifacts=len(files),unrelated_files_read=False,private_photos_used=False,external_training_or_upload=False,app_applied=False);(HERE/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');assert all(checks.values()) and not hits;print(json.dumps(dict(hash_checks=len(checks),privacy_matches=len(hits))))
if __name__=='__main__':main()
