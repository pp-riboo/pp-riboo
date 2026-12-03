"""Check unchanged parents, frozen inference, and private identifier exclusion."""
from pathlib import Path
import hashlib,json,os
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent;PROJECT=RESEARCH.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(4194304),b''):h.update(data)
 return h.hexdigest()
def main():
 checks={};protocol=read(HERE/'protocol.json')
 for name,digest in read(HERE/'predictions-frozen.json')['files'].items():checks['new:'+name]=sha(HERE/name)==digest
 for name,digest in read(RESEARCH/'vision_v46_eval/predictions-frozen.json')['files'].items():checks['parent:'+name]=sha(RESEARCH/'vision_v46_eval'/name)==digest
 checks['parent_predictions']=sha(RESEARCH/'vision_v46_eval/predictions.json')==protocol['parent_predictions_sha256'];checks['parent_policy']=sha(RESEARCH/'vision_v46_eval/frozen.json')==protocol['parent_freeze_sha256'];checks['v47_model']=sha(RESEARCH/'parts_v47_train/model.pt')==protocol['new_model_sha256'];checks['v47_freeze']=sha(RESEARCH/'parts_v47_train/frozen.json')==protocol['new_freeze_sha256'];checks['parent_runtime']=sha(RESEARCH/'vision_v46_eval/runtime46.py')==protocol['runtime_source_sha256']
 for name,digest in read(RESEARCH/'vision_v46_eval/preserve.json').items():checks['app:'+name]=sha(PROJECT/name)==digest
 keys=[os.environ.get(k,'').lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];keys=[k for k in keys if len(k)>2];hits=[]
 for p in HERE.rglob('*'):
  if p.is_file() and p.suffix in ['.py','.json','.md','.txt'] and any(k in p.read_text(encoding='utf-8',errors='replace').lower() for k in keys):hits.append(p.relative_to(HERE).as_posix())
 result=dict(hash_checks=checks,private_identifier_files=hits,external_upload=False,app_applied=False);(HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');assert all(checks.values()) and not hits;print(json.dumps(dict(hash_checks=len(checks),private_identifier_matches=len(hits))))
if __name__=='__main__':main()
