"""Independent artifact/split checks, no training or threshold modifications."""
from pathlib import Path
import os,json,hashlib,zipfile
from PIL import Image,ImageOps
import torch
ROOT=Path(__file__).resolve().parents[2];AREA=Path(__file__).resolve().parent;OUT=AREA/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=read(OUT/'frozen.json');assert sha(AREA/'protocol.json')==lock['protocol_sha256'] and sha(AREA/'records.json')==lock['records_sha256'] and sha(AREA/'banks.json')==lock['banks_sha256']
assert all(sha(AREA/f)==h for f,h in lock['source_hashes'].items())
for arm,h in lock['checkpoints'].items():
    assert sha(OUT/(arm+'.pt'))==h
    ck=torch.load(OUT/(arm+'.pt'),weights_only=True);assert all(torch.isfinite(v).all() for v in ck['state'].values())
rows=read(AREA/'records.json');roles={};files={};filehashroles={};pixelroles={};queryhash=set()
for r in rows:
    c=r['category'];assert c not in roles or roles[c]==r['split'];roles[c]=r['split'];assert r['image'] not in r['references']
    for p in [r['image'],*r['references']]:
        assert p not in files or files[p]==r['split'];files[p]=r['split']
for i,(p,role) in enumerate(files.items()):
    path=ROOT/p;h=sha(path);assert h not in filehashroles or filehashroles[h]==role;filehashroles[h]=role
    with Image.open(path) as im:
        a=ImageOps.exif_transpose(im).convert('RGB');ph=hashlib.sha256(str(a.size).encode()+a.tobytes()).hexdigest()
    assert ph not in pixelroles or pixelroles[ph]==role;pixelroles[ph]=role
    if i%150==0:print('Pixel audit',i,'/',len(files),flush=True)
manifest=read(OUT/'manifest.json');assert manifest['checkpoint']==lock['selected_arm']+'.pt'
assert all(sha(OUT/r['file'])==r['sha256'] for r in manifest['banks'].values())
apk=ROOT/'unity/Builds/emulator-v29/yaneodo-dev.apk';inputs=read(AREA/'emulator-inputs.json')
with zipfile.ZipFile(apk) as z:
    assert z.testzip() is None
    for row in inputs:assert hashlib.sha256(z.read('assets/EmulatorV29/'+row['image'])).hexdigest()==row['sha256']
    omr=(ROOT/'unity/Assets/Yaneodo/Resources/Lego/candidate-21340.json').read_bytes()
    assert any(omr in z.read(n) for n in z.namelist())
    private=[v for v in [os.environ.get('USERNAME'),os.environ.get('COMPUTERNAME'),os.environ.get('USERPROFILE')] if v and len(v)>2]
    needles=[v.encode('utf-8') for v in private];hits=[]
    for n in z.namelist():
        b=z.read(n)
        if any(v in b for v in needles):hits.append('APK entry')
assert not hits
texts=list(AREA.glob('*.py'))+list(AREA.glob('*.json'))+list(OUT.glob('*.json'))
for p in texts:
    if any(v in p.read_bytes() for v in needles):hits.append(p.relative_to(ROOT).as_posix())
assert not hits
proof=read(OUT/'training-proof.json');assert all(r['cuda'] and r['nonzero_gradient'] and r['changed_tensors']>0 and r['optimizer_steps']==1200 for r in proof.values())
record=dict(frozen_artifacts_verified=True,query_records=len(rows),unique_input_files=len(files),cross_split_file_hash_overlap=0,cross_split_decoded_pixel_overlap=0,cross_split_category_overlap=0,query_self_reference=0,new_public_frames=len(read(AREA/'source/acquisition.json')['records']),new_independent_real_missing_dataset=False,previously_evaluated_held_objects=True,training_device=proof['multi']['gpu'],gpu_optimizer_steps_total=sum(r['optimizer_steps'] for r in proof.values()),backbone_frozen=True,development_selected_arm=lock['selected_arm'],apk_inputs_verified=len(inputs),known_environment_identity_matches=0,default_guide_model_changed=False)
(OUT/'verification.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(json.dumps(record),flush=True)
