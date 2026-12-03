"""Real HTTP neural inference; generated development inputs and public real photos separate."""
from pathlib import Path
from io import BytesIO
import httpx,json,sys
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.excepthook=lambda t,v,b:print('API check failed:',t.__name__,str(v)[:160])
events=[]
with httpx.Client(base_url='http://127.0.0.1:8034',timeout=90) as c:
    r=c.post('/v1/sessions',json=dict(guide_id='lego-31040-car',analysis_mode='real',mode='on_demand',progression='model_trial'));r.raise_for_status();state=r.json();base='/v1/sessions/'+state['id'];parent=None
    cases=[('car-01','research/car_v33/renders/dev-s1-v05-normal.png','diagnostic_synthetic','passed'),('car-18','research/car_v33/renders/dev-s18-v02-target.png','diagnostic_synthetic','needs_correction'),('car-18','research/car_v33/renders/dev-s18-v02-normal.png','diagnostic_synthetic','passed'),('car-21','research/car_v34/renders/dev-v00-part55.png','diagnostic_synthetic','uncertain'),('car-21','research/car_v34/reference/review-08.jpg','gallery','uncertain')]
    for step,path,origin,expected in cases:
        if parent is None or parent['step_id']!=step:c.post(base+'/skip',json=dict(step_id=step)).raise_for_status();parent=None
        out=BytesIO()
        with Image.open(ROOT/path) as im:im.convert('RGB').save(out,format='JPEG',quality=95)
        data=dict(session_id=state['id'],step_id=step,input_origin=origin)
        if parent:data['parent_inspection_id']=parent['id']
        r=c.post('/v1/inspections',data=data,files=dict(image=('selected.jpg',out.getvalue(),'image/jpeg')));r.raise_for_status();result=r.json()
        assert result['source']=='model' and not result['can_advance']
        assert result['status']==expected,(path,result['status'])
        assert c.post(base+'/advance',json=dict(inspection_id=result['id'])).status_code==409
        if expected=='passed':assert c.post(base+'/trial-advance',json=dict(inspection_id=result['id'])).status_code==200
        else:assert c.post(base+'/trial-advance',json=dict(inspection_id=result['id'])).status_code==409
        if step=='car-21':assert not result['issues'],'Unknown missing must not get a default wheel repair'
        if expected=='needs_correction':assert result['issues'][0]['part_ids']==['root/64','root/65','root/66']
        events.append(dict(input=path,origin=origin,status=result['status'],model_version=result['model_version'],can_advance=result['can_advance'],can_trial_advance=result['can_trial_advance'],part_ids=result['issues'][0]['part_ids'] if result['issues'] else [],new_capture=not parent or parent['capture_id']!=result['capture_id'],reason=result['reason']))
        parent=result if expected!='passed' else None
    final=c.get(base).json();assert not final['completed'] and not final['model_trial_completed'] and final['verified_step_ids']==[]
report=dict(records=events,trial_steps=final['model_trial_verified_step_ids'],verified_steps=final['verified_step_ids'],synthetic_and_real_separate=True,real_accuracy_validated=False)
(ROOT/'docs/car34-api-check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(report,ensure_ascii=False))
