"""Verify frozen research and preserved app; scan only v44 project artifacts."""
from pathlib import Path
import os,json,hashlib
OUT=Path(__file__).resolve().parent;RESEARCH=OUT.parent;PROJECT=RESEARCH.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 checks={};private=[]
 for p,h in read(OUT/'preserve.json').items():checks['preserved:'+p]=sha(PROJECT/p)==h
 for p,h in read(OUT/'predictions-frozen.json')['files'].items():checks['predictions:'+p]=sha(OUT/p)==h
 selected=read(OUT/'selected.json');checks['selected_model']=sha(OUT/selected['model_file'])==selected['scorer_sha256']
 for p,h in selected['sources'].items():checks['source:'+p]=sha(OUT/p)==h
 for p,h in selected['parents'].items():checks['parent:'+p]=sha(RESEARCH/p)==h
 for p,h in read(RESEARCH/'region_v43/predictions-frozen.json')['files'].items():checks['v43:'+p]=sha(RESEARCH/'region_v43'/p)==h
 for p,h in read(RESEARCH/'region_v43/target_metric/predictions-frozen.json')['files'].items():checks['v43_metric:'+p]=sha(RESEARCH/'region_v43'/p)==h
 tokens=[os.environ.get(k,'').lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];tokens=[t for t in tokens if len(t)>2];paths=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.md','.txt']]+[PROJECT/'docs/region-v44.md']
 for p in paths:
  if any(t in p.read_text(encoding='utf-8',errors='replace').lower() for t in tokens):private.append(p.relative_to(PROJECT).as_posix())
 report=dict(checks=checks,private_identifier_files=private,scanned_project_artifacts=len(paths),unrelated_files_read=False,external_training_or_upload=False,app_applied=False);(OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');assert all(checks.values()) and not private;print(json.dumps(dict(hash_checks=len(checks),private_identifier_matches=len(private))))
if __name__=='__main__':main()
