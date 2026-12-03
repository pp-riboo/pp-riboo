"""Audit the explicit inference bundle and build a reproducible ZIP. No upload."""
import ast,hashlib,json,os,re,zipfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];BUNDLE=ROOT/'dist/truck-real-v60'
allowed={'infer.py','crop.py','backbone.pt','heads.pt','model.json','evaluation.json','requirements.txt','README.md','LICENSE-DINOv2.txt','MODEL_CARD-DINOv2.md'}
files=[p for p in BUNDLE.rglob('*') if p.is_file() and (p.relative_to(BUNDLE).as_posix() in allowed or (p.relative_to(BUNDLE).as_posix().startswith('vendor/dinov2/') and p.suffix=='.py'))]
patterns=[rb'(?i)[a-z]:[\\/]+Users[\\/]+',rb'(?i)(?:DESKTOP|LAPTOP)-[A-Za-z0-9]{5,}',rb'(?:AKIA|ASIA)[A-Z0-9]{16}',rb'gh[pousr]_[A-Za-z0-9]{30,}',rb'github_pat_[A-Za-z0-9_]{30,}',b'-----BEGIN '+b'PRIVATE KEY-----']
rows=[]
for p in sorted(files):
    data=p.read_bytes();name=p.relative_to(BUNDLE).as_posix()
    for pattern in patterns:
        if re.search(pattern,data):raise RuntimeError('Potential private value in '+name)
    for field in ('USERNAME','COMPUTERNAME'):
        value=os.environ.get(field,'')
        if len(value)>2 and (value.encode('utf-8') in data or value.encode('utf-16-le') in data):raise RuntimeError('Local identity in '+name)
    if p.suffix=='.py':ast.parse(data.decode('utf-8'))
    rows.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
def check(x):
    if isinstance(x,dict):
        for key,val in x.items():
            if not isinstance(key,str):raise RuntimeError('Non-string tensor key')
            check(val)
    elif not isinstance(x,torch.Tensor) or not torch.isfinite(x).all():raise RuntimeError('Non-tensor or invalid checkpoint payload')
for name in ('backbone.pt','heads.pt'):check(torch.load(BUNDLE/name,map_location='cpu',weights_only=True))
report={'schema_version':1,'files':rows,'tensor_only_weights':True,'source_identity_secret_scan_findings':0,'training_photos_included':False,'image_features_included':False,'absolute_pc_paths_included':False,'limitations':'Pattern scan and tensor schema inspection; not a formal guarantee against learned information leakage.'}
(BUNDLE/'MANIFEST.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
files.append(BUNDLE/'MANIFEST.json')
archive=ROOT/'dist/truck-real-v60-experimental.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files):
        info=zipfile.ZipInfo('truck-real-v60/'+p.relative_to(BUNDLE).as_posix(),date_time=(2026,12,4,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;z.writestr(info,p.read_bytes())
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
(ROOT/'dist/truck-real-v60-experimental.sha256').write_text(digest+'  '+archive.name+'\n',encoding='ascii')
print(json.dumps({'files':len(files),'bytes':archive.stat().st_size,'sha256':digest,'findings':0}))
