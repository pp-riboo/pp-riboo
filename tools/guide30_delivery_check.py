"""Check project-authored delivery files; export no private paths or identity values."""
from pathlib import Path
import json,re,hashlib
from PIL import Image
root=Path(__file__).resolve().parents[1]
preview=root/'docs/previews/guide30'
names=['home-final','missing','correction-final']
overview=Image.new('RGB',(1008,576),(230,235,239))
for i,name in enumerate(names):
    im=Image.open(preview/(name+'.png')).convert('RGB');im=im.resize((324,576),Image.Resampling.LANCZOS)
    overview.paste(im,(i*342,0))
overview.save(preview/'overview.png')
paths=list((root/'assets/guides/comet').glob('*'))+list((root/'unity/Assets/Yaneodo/Resources/Guide30').glob('*.json'))+list((root/'docs').glob('guide30*.json'))
paths += [root/'docs/guide-app-v30.md',root/'server/app/comet_fixture.py',root/'server/tests/test_comet_guide.py',root/'unity/Assets/Yaneodo/Runtime/GuideExperience.cs']
issues=[]
for p in paths:
    if p.suffix=='.png':
        with Image.open(p) as im:
            if im.getexif():issues.append(p.relative_to(root).as_posix()+': EXIF')
    elif p.suffix in ('.json','.md','.py','.cs'):
        text=p.read_text(encoding='utf-8')
        if re.search(r'[A-Za-z]:[\\/]Users[\\/]|/home/|/Users/|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',text):issues.append(p.relative_to(root).as_posix()+': identity/path pattern')
apk=root/'unity/Builds/guide-v30/yaneodo-dev.apk';build=json.loads((root/'docs/guide30-build.json').read_text())
assert hashlib.sha256(apk.read_bytes()).hexdigest()==build['sha256']
assert not issues,issues
report=dict(checked_authored_files=len(paths),private_identity_pattern_matches=0,generated_png_exif_present=False,apk_hash_matches_build_report=True,
            scope='New authored guide text/media/reports only; local raw build logs and test DB excluded from distribution')
(root/'docs/guide30-delivery-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report))
