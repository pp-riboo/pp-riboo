"""Check actual car neural inference and progression through the running local API."""
from pathlib import Path
from io import BytesIO
import json,httpx
from PIL import Image
AREA=Path(__file__).resolve().parent
with httpx.Client(base_url='http://127.0.0.1:8033',timeout=60) as c:
 guide=c.get('/v1/guides/lego-31040-car');guide.raise_for_status();assert guide.json()['step_count']==21
 fixture=c.post('/v1/sessions',json=dict(guide_id='lego-31040-car',analysis_mode='fixture'));assert fixture.status_code==403
 r=c.post('/v1/sessions',json=dict(guide_id='lego-31040-car',analysis_mode='real',progression='model_trial'));r.raise_for_status();state=r.json();base='/v1/sessions/'+state['id'];events=[];parent=None
 for step,file in [('car-01','dev-s1-v05-normal.png'),('car-21','dev-s21-v05-target.png'),('car-21','dev-s21-v05-normal.png')]:
  if parent is None or parent['step_id']!=step:c.post(base+'/skip',json=dict(step_id=step)).raise_for_status();parent=None
  with Image.open(AREA/'renders'/file) as im:
   out=BytesIO();im.convert('RGB').save(out,format='JPEG',quality=95)
  data=dict(session_id=state['id'],step_id=step,input_origin='diagnostic_synthetic')
  if parent:data['parent_inspection_id']=parent['id']
  r=c.post('/v1/inspections',data=data,files={'image':('photo.jpg',out.getvalue(),'image/jpeg')});r.raise_for_status();result=r.json()
  assert result['source']=='model' and result['model_version']=='car-v33' and not result['can_advance']
  body=dict(inspection_id=result['id']);assert c.post(base+'/advance',json=body).status_code==409
  advanced=c.post(base+'/trial-advance',json=body)
  if 'target' in file:
   assert result['status']=='needs_correction' and advanced.status_code==409
   assert result['issues'][0]['part_ids']==['root/76','root/77']
   assert result['issues'][0]['model_key']=='car-step-21'
  else:
   assert result['status']=='passed' and result['can_trial_advance'] and advanced.status_code==200
   assert advanced.json()['verified_step_ids']==[] and not advanced.json()['completed'] and not advanced.json()['model_trial_completed']
   assert c.post(base+'/trial-advance',json=body).status_code==409
  events.append(dict(image=file,status=result['status'],part_ids=result['issues'][0]['part_ids'] if result['issues'] else [],source=result['source'],can_advance=result['can_advance'],can_trial_advance=result['can_trial_advance'],reinspection=bool(parent),new_capture=parent is None or parent['capture_id']!=result['capture_id']))
  parent=result if 'target' in file else None
 final=c.get(base).json();assert final['model_trial_verified_step_ids']==['car-01','car-21']
 report=dict(scope='Development synthetic inputs through actual model; not real-photo validation',guide_steps=21,records=events,verified_steps=final['verified_step_ids'],trial_steps=final['model_trial_verified_step_ids'],skipped_steps_not_completed=not final['model_trial_completed'],fixture_rejected=True)
 (AREA/'results/api-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
