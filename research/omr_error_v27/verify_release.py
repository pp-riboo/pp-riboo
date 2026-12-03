"""Check only project-owned deliverables; do not print local identity values."""
import os,json,zipfile,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
values=[os.environ.get(k,'') for k in ('USERNAME','COMPUTERNAME','USERPROFILE')]
needles=[]
for value in values:
    for spelling in {value,value.replace('\\','/')}:
        for encoding in ('utf-8','utf-16-le'):
            b=spelling.encode(encoding)
            if len(b)>=4:needles.append(b)
count=0;hits=[]
def check(data,where):
    global count
    count+=1
    if any(n in data for n in needles):hits.append(where)
apk=root/'unity/Builds/omr-error-v27/yaneodo-dev.apk'
asset=(root/'unity/Assets/Yaneodo/Resources/Lego/candidate-21340.json').read_bytes();embedded=False
with zipfile.ZipFile(apk) as z:
    for name in z.namelist():
        data=z.read(name);check(data,'apk/'+name)
        embedded=embedded or asset in data
assert embedded,'OMR reference asset not found'
for folder in ('omr_error_v27','omr_error_v27b'):
    for p in (root/'research'/folder).rglob('*'):
        if p.suffix in ('.json','.jsonl','.py'):
            check(p.read_bytes(),p.relative_to(root).as_posix())
        elif p.suffix=='.pt':
            with zipfile.ZipFile(p) as z:
                for name in z.namelist():
                    if name.endswith('.pkl'):check(z.read(name),p.relative_to(root).as_posix()+'/metadata')
for relative in ('README.md','docs/omr-learning-v27.md','server/README.md','server/.env.example',
                 'server/app/config.py','server/app/main.py','server/app/research_schemas.py',
                 'server/app/research_inference.py','server/tests/test_experimental_omr.py',
                 'unity/Assets/Yaneodo/Editor/OmrTrainingRender.cs',
                 'unity/Assets/Yaneodo/Runtime/YaneodoApp.cs'):
    check((root/relative).read_bytes(),relative)
result={'apk_sha256':hashlib.sha256(apk.read_bytes()).hexdigest(),
        'full_omr_asset_embedded':embedded,'checked_entries':count,
        'known_local_identifier_matches':len(hits),'matched_artifacts':hits,
        'scope':'Exact environment username/computer/home-path matches in APK, new research text and checkpoint metadata; no claim to detect all personal information',
        'external_upload':False,'physical_device_test':False}
(root/'docs/omr-v27-release-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2));assert not hits,'Review project artifact identity matches'
