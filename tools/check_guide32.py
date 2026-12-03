"""Check authored video coverage, source integrity and local-only delivery."""
from pathlib import Path
import json,hashlib,re
from PIL import Image,ImageChops
import imageio_ffmpeg
ROOT=Path(__file__).resolve().parents[1]
guide=json.loads((ROOT/'assets/guides/car32/guide.json').read_text(encoding='utf-8'))
mesh=json.loads((ROOT/'unity/Assets/Yaneodo/Resources/Lego/car-31040.json').read_text())
ids=[p for s in guide['steps'] for p in s['part_ids']]
assert len(ids)==len(set(ids))==65 and set(ids)=={p['id'] for p in mesh['parts']}
assert [s['index'] for s in guide['steps']]==list(range(1,22))
assert [s['manual_page'] for s in guide['steps']]==[(i+1)//2+1 for i in range(1,22)]
assert mesh['source_sha256']==hashlib.sha256((ROOT/'assets/guides/car32/sources/31040.ldr').read_bytes()).hexdigest()
motions=[]
for s in guide['steps']:
 a=96+(s['index']-1)*108;b=a+107
 with Image.open(ROOT/f'tmp/guide32/car/{a:05d}.png') as first,Image.open(ROOT/f'tmp/guide32/car/{b:05d}.png') as last:
  diff=ImageChops.difference(first,last);assert diff.getbbox(),s['index']
 motions.append(s['index'])
counts={}
for p in (ROOT/'unity/Assets/StreamingAssets/Guide32').glob('*.mp4'):
 count,seconds=imageio_ffmpeg.count_frames_and_secs(str(p));counts[p.name]=dict(frames=count,seconds=seconds)
 if p.name.startswith('step-'):assert count==144 and abs(seconds-6)<.05
 else:assert count==2916 and abs(seconds-121.5)<.05
frozen=json.loads((ROOT/'research/comet_v31/results/frozen.json').read_text());assert hashlib.sha256((ROOT/'research/comet_v31/results/head.pt').read_bytes()).hexdigest()==frozen['checkpoint_sha256']
paths=[ROOT/'docs/guide32-video.json',ROOT/'assets/guides/car32/guide.json',ROOT/'assets/guides/car32/provenance.json']+list((ROOT/'dist/guide32').glob('*.srt'))
for p in paths:
 assert not re.search(r'[A-Za-z]:[\\/]Users[\\/]|/home/|/Users/|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',p.read_text(encoding='utf-8')),p.name
report=dict(car_parts_unique_and_complete=True,manual_steps=21,moving_steps=motions,media=counts,existing_ai_checkpoint_unchanged=True,existing_v31_apk_preserved=(ROOT/'unity/Builds/guide-v31/yaneodo-dev.apk').exists(),private_identity_patterns_in_checked_deliverables=0,external_ai_used=False,car_error_scene='authored_not_neural_prediction',physical_ar_tested=False)
(ROOT/'docs/guide32-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
