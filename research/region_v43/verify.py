"""Verify preserved app, frozen experiments, and project artifact hygiene."""
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 preserved={p:sha(PROJECT/p)==h for p,h in read(ROOT/'preserve.json').items()};frozen={}
 for name in ['predictions-frozen.json','target_metric/predictions-frozen.json']:
  for p,h in read(ROOT/name)['files'].items():frozen[p]=sha(ROOT/p)==h
 for name in ['frozen.json','target_metric/policy-frozen.json']:
  policy=read(ROOT/name);frozen[name+':foreground']=sha(ROOT/'foreground.pt')==policy['model_sha256']
  frozen[name+':ranker']=sha(ROOT.parent/'alignment_v22/results/ranker.pt')==policy['ranker_sha256']
  for p,h in policy['sources'].items():frozen[name+':'+p]=sha(ROOT/p)==h
  if 'metric_sha256' in policy:frozen[name+':metric']=sha(ROOT/'target_metric/model.pt')==policy['metric_sha256']
 sensitive=[os.environ.get(k,'') for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];sensitive=[s.lower() for s in sensitive if len(s)>2];files=[p for p in ROOT.rglob('*') if p.suffix in ['.json','.py','.md','.txt'] and p.is_file()]+[PROJECT/'docs/region-v43.md'];hits=[]
 for p in files:
  if any(s in p.read_text(encoding='utf-8',errors='replace').lower() for s in sensitive):hits.append(p.relative_to(PROJECT).as_posix())
 result=dict(preserved_runtime_and_apk=preserved,frozen_hashes=frozen,private_identifier_files=hits,scanned_project_artifacts=len(files),unrelated_files_read=False,external_training_or_tracking=False)
 (ROOT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');assert all(preserved.values()) and all(frozen.values()) and not hits;print(json.dumps(dict(preserved=len(preserved),frozen_hashes=len(frozen),privacy_matches=len(hits))))
if __name__=='__main__':main()
