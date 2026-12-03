"""Project-only delivery checks, no identifying paths in the saved report."""
from pathlib import Path
import hashlib,json,re,sqlite3
from PIL import Image
root=Path(__file__).resolve().parents[1];area=root/'research/comet_v31';preview=root/'docs/previews/guide31'
overview=Image.new('RGB',(1008,576),(230,235,239))
for i,name in enumerate(('ai-normal-trial','ai-missing','ai-3d')):
    im=Image.open(preview/(name+'.png')).convert('RGB').resize((324,576),Image.Resampling.LANCZOS);overview.paste(im,(i*342,0))
overview.save(preview/'overview.png')
paths=list(area.glob('*.json'))+list((area/'results').glob('*.json'))+[root/'docs/comet-ai-v31.md']+list((root/'docs').glob('guide31*.json'))
findings=[]
for p in paths:
    s=p.read_text(encoding='utf-8')
    if re.search(r'[A-Za-z]:[\\/]Users[\\/]|/home/|/Users/|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',s):findings.append(p.relative_to(root).as_posix())
for p in (area/'public').glob('*.jpg'):
    with Image.open(p) as im:assert not im.getexif()
frozen=json.loads((area/'results/frozen.json').read_text());assert hashlib.sha256((area/'results/head.pt').read_bytes()).hexdigest()==frozen['checkpoint_sha256']
assert frozen['real_photo_approval_validated'] is False and frozen['test_used_for_selection'] is False
build=json.loads((root/'docs/guide31-build.json').read_text());assert hashlib.sha256((root/build['apk']).read_bytes()).hexdigest()==build['sha256']
db=root/'server/var-guide31/guide.sqlite3';c=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
actual_approvals=c.execute('SELECT count(*) FROM inspections WHERE can_advance=1').fetchone()[0]
sources=dict(c.execute('SELECT source,count(*) FROM inspections GROUP BY source').fetchall())
rechecks=c.execute('SELECT count(*) FROM inspections WHERE parent_inspection_id IS NOT NULL').fetchone()[0]
trial_rows=c.execute("SELECT model_trial_verified_step_ids,verified_step_ids,completed FROM guide_sessions WHERE progression='model_trial'").fetchall()
trial_steps=sum(len(json.loads(row[0])) for row in trial_rows)
assert all(json.loads(row[1])==[] and not row[2] for row in trial_rows)
c.close()
assert actual_approvals==0 and not findings
report=dict(checked_authored_texts=len(paths),private_identity_pattern_matches=0,public_photo_exif_removed=True,model_hash_matches=True,apk_hash_matches=True,
    test_labels_used_for_tuning=False,real_approval_count=actual_approvals,inspection_sources=sources,reinspection_count=rechecks,model_trial_step_count=trial_steps,trial_records_separate_from_real_approval=True,
    images_sent_to_external_ai=False,external_training_tracking=False,physical_camera_or_ar_verified=False)
(root/'docs/guide31-delivery-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
