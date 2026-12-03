from pathlib import Path
import json,hashlib,re,os,zipfile
ROOT=Path(__file__).resolve().parents[1];AREA=ROOT/'research/guide_v41';OUT=AREA/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=json.loads((OUT/'frozen.json').read_text())
for file,key in [('model.pt','model_sha256')]:assert sha(OUT/file)==lock[key]
for file,key in [('train.py','train_source_sha256'),('model.py','model_source_sha256'),('data.py','data_source_sha256'),('refine.py','refinement_source_sha256')]:assert sha(AREA/file)==lock[key]
tokens=[v for v in [os.environ.get('USERNAME'),os.environ.get('USERPROFILE'),os.environ.get('COMPUTERNAME')] if v and len(v)>1]
def clean(s):
 s=re.sub(r'(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s"<>]+','<USER_HOME>',s)
 for t in sorted(tokens,key=len,reverse=True):s=re.sub(re.escape(t),'<LOCAL_ID>',s,flags=re.I)
 return s
for p in (ROOT/'tmp').glob('guide41-*.log'):
 s=p.read_text(encoding='utf-8',errors='replace');p.write_text(clean(s),encoding='utf-8')
files=list(AREA.glob('*.py'))+list(AREA.glob('*.json'))+list(OUT.glob('*.json'))+[ROOT/'docs/guide-v41.md',ROOT/'tools/guide41_unity.py',ROOT/'unity/Assets/Yaneodo/Editor/GuideEval41.cs'];hits=[]
for p in files:
 if p.exists():
  s=p.read_text(encoding='utf-8')
  if s!=clean(s):hits.append(p.relative_to(ROOT).as_posix())
model_hits=[]
for p in OUT.glob('*.pt'):
 with zipfile.ZipFile(p) as z:
  for n in z.namelist():
   if n.endswith('.pkl'):
    s=z.read(n).decode('utf-8',errors='ignore')
    if s!=clean(s):model_hits.append(p.name)
report=dict(selected_files=len(files),identifier_hits=hits,model_metadata_hits=model_hits,frozen_hashes_verified=True,external_training_or_tracking=False,user_photos_used=False,app_applied=False,scope='New v41 artifacts; known local identity markers, not universal PII detection')
(ROOT/'docs/guide41-privacy-check.json').write_text(json.dumps(report,indent=2));assert not hits+model_hits;print(json.dumps(report))
