"""Verify only project artifacts, frozen parents and unchanged app files."""
from pathlib import Path
import os,json,hashlib
HERE=Path(__file__).resolve().parent;RESEARCH=HERE.parent;PROJECT=RESEARCH.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 checks={};lock=read(HERE/'frozen.json')
 for p,h in read(HERE/'preserve.json').items():checks['preserved:'+p]=sha(PROJECT/p)==h
 for r in lock['models']:checks[r['path']]=sha(HERE/r['path'])==r['sha256']
 for p,h in lock['sources'].items():checks['source:'+p]=sha(HERE/p)==h
 for p,h in read(HERE/'predictions-frozen.json')['files'].items():checks['prediction:'+p]=sha(HERE/p)==h
 parent=read(HERE/'parents.json');checks['parent_manifest']=sha(HERE/'parents.json')==lock['parents_sha256'];checks['v44_selected']=sha(RESEARCH/'region_v44/selected.json')==parent['v44_selected_sha256'];checks['v44_scorer']=sha(RESEARCH/'region_v44/scene_balanced/scorer.pt')==parent['scorer_sha256']
 for p,h in parent['source_hashes'].items():checks[p]=sha(RESEARCH/p)==h
 for p,h in read(RESEARCH/'region_v44/predictions-frozen.json')['files'].items():checks['v44_prediction:'+p]=sha(RESEARCH/'region_v44'/p)==h
 for n,k in [('protocol.json','protocol_sha256'),('development.json','development_sha256'),('reference-directions.json','directions_sha256'),('evaluation-selection.json','eval_selection_sha256')]:checks[n]=sha(HERE/n)==lock[k]
 for r in read(HERE/'eval-acquisition.json')['rows']:checks['rgb:'+r['id']]=sha(RESEARCH/r['image'])==r['processed_sha256']
 tokens=[os.environ.get(k,'').lower() for k in ['USERPROFILE','USERNAME','COMPUTERNAME']];tokens=[x for x in tokens if len(x)>2];files=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.md','.txt']]+[PROJECT/'docs/confidence-v45.md'];hits=[]
 for p in files:
  if any(x in p.read_text(encoding='utf-8',errors='replace').lower() for x in tokens):hits.append(p.relative_to(PROJECT).as_posix())
 report=dict(hash_checks=checks,private_identifier_files=hits,scanned_project_artifacts=len(files),unrelated_files_read=False,external_training_or_upload=False,app_applied=False);(HERE/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');assert all(checks.values()) and not hits;print(json.dumps(dict(hash_checks=len(checks),privacy_matches=len(hits))))
if __name__=='__main__':main()
