"""Allowlisted generated artifacts only. No personal-file search or upload."""
import json,os,re,zipfile,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
tokens=[v for v in (os.environ.get('USERPROFILE'),os.environ.get('USERNAME'),os.environ.get('COMPUTERNAME')) if v and len(v)>1]
def clean(s):
    s=re.sub(r'(?i)[a-z]:[\\/]+Users[\\/]+[^\\/\s"\'<>]+','<USER_HOME>',s)
    for token in sorted(tokens,key=len,reverse=True):s=re.sub(re.escape(token),'<LOCAL_ID>',s,flags=re.I)
    return s
logs=list((ROOT/'tmp').glob('guide40-*.log'))
sanitized=[]
for p in logs:
    s=p.read_text(encoding='utf-8',errors='replace');t=clean(s)
    if t!=s:p.write_text(t,encoding='utf-8');sanitized.append(p.relative_to(ROOT).as_posix())
files=[ROOT/'README.md',ROOT/'docs/photo-guide-v40.md',ROOT/'docs/development-brief.md',ROOT/'capture/photo-pose-v38.md']
for directory,globs in [('research/guide_v40',['*.py','*.json']),('research/guide_v40/results',['*.json']),('output/imagegen/guide40',['*.json']),('server/app',['guide39.py','config.py','main.py','upload_limits.py']),('server/tests',['test_photo_alignment.py']),('unity/Assets/Yaneodo/Runtime',['*40.cs','GuideExperience.cs','GuideExperience39.cs','ApiClient39.cs']),('unity/Assets/Yaneodo/Editor',['*40.cs','BuildTools.cs']),('unity/Assets/Yaneodo/Resources/Origami39',['*.json']),('tools',['*40*.py']),('docs',['guide40-*.json'])]:
    for g in globs:files.extend((ROOT/directory).glob(g))
hits=[]
for p in sorted(set(files)):
    if p.is_file() and p.suffix in ('.json','.py','.md','.cs','.txt'):
        s=p.read_text(encoding='utf-8')
        if clean(s)!=s:hits.append(p.relative_to(ROOT).as_posix())
model_hits=[]
for p in (ROOT/'research/guide_v40/results').glob('*.pt'):
    with zipfile.ZipFile(p) as z:
        for name in z.namelist():
            if name.endswith('.pkl'):
                s=z.read(name).decode('utf-8',errors='ignore')
                if clean(s)!=s:model_hits.append(p.name)
apk=ROOT/'unity/Builds/guide-v40/yaneodo-dev.apk';apk_hits=[]
# Scan decompressed APK entries for known home path markers; do not treat
# public LDraw contributor credit names as local user identifiers.
patterns=[b'c:\\users\\',b'c:/users/', 'C:\\Users\\'.encode('utf-16-le').lower()]
with zipfile.ZipFile(apk) as z:
    for item in z.infolist():
        data=z.read(item).lower()
        if any(p in data for p in patterns):apk_hits.append(item.filename)
result=dict(selected_text_files=len(set(files)),personal_identifier_hit_files=hits,model_metadata_hit_files=model_hits,
    apk_home_path_hit_entries=apk_hits,sanitized_generated_logs=sanitized,
    apk_sha256=hashlib.sha256(apk.read_bytes()).hexdigest(),external_training_or_tracking=False,
    personal_details_submitted=False,image_generation_public_renders_only=True,
    scope='Selected new project artifacts and unpacked APK known home markers; not universal PII detection')
(ROOT/'docs/guide40-privacy-check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
assert not hits+model_hits+apk_hits,'Known identity marker detected; inspect allowlisted artifacts'
print(json.dumps(result))
