"""Actual model trial progression, separate from validated assembly approval."""
from pathlib import Path
from io import BytesIO
import json
import httpx
from PIL import Image

area=Path(__file__).resolve().parent
with httpx.Client(base_url='http://127.0.0.1:8031',timeout=60) as c:
    r=c.post('/v1/sessions',json={'guide_id':'lego-21340-comet','analysis_mode':'real','progression':'model_trial'})
    r.raise_for_status();state=r.json();base='/v1/sessions/'+state['id'];records=[];parent=None
    for step,file in [('comet-01','dev-s1-v08-normal.png'),('comet-05','dev-s5-v08-target.png'),('comet-05','dev-s5-v08-normal.png'),('comet-05','dev-s5-v14-target.png')]:
        if not parent or parent['step_id']!=step:
            c.post(base+'/skip',json={'step_id':step}).raise_for_status();parent=None
        with Image.open(area/'renders'/file) as im:
            out=BytesIO();im.convert('RGB').save(out,format='JPEG',quality=95)
        data={'session_id':state['id'],'step_id':step,'input_origin':'diagnostic_synthetic'}
        if parent:data['parent_inspection_id']=parent['id']
        r=c.post('/v1/inspections',data=data,files={'image':('image.jpg',out.getvalue(),'image/jpeg')});r.raise_for_status();result=r.json()
        assert result['source']=='model' and not result['can_advance']
        body={'inspection_id':result['id']}
        assert c.post(base+'/advance',json=body).status_code==409
        moved=c.post(base+'/trial-advance',json=body)
        if step=='comet-01':
            assert result['can_trial_advance'] and moved.status_code==200
            s=moved.json();assert s['current_step_id']=='comet-02' and s['model_trial_verified_step_ids']==['comet-01']
            assert s['verified_step_ids']==[] and not s['completed']
        else:assert not result['can_trial_advance'] and moved.status_code==409
        records.append(dict(file=file,status=result['status'],source=result['source'],can_trial_advance=result['can_trial_advance'],can_advance=result['can_advance'],trial_advance_http=moved.status_code,part_ids=result['issues'][0]['part_ids'] if result['issues'] else [],reinspection=bool(parent),new_capture=not parent or parent['capture_id']!=result['capture_id']))
        parent=result if step!='comet-01' else None
    final=c.get(base).json()
    report=dict(origin='synthetic_development_actual_neural_inference',records=records,trial_steps=final['model_trial_verified_step_ids'],verified_steps=final['verified_step_ids'],fixture_steps=final['fixture_verified_step_ids'])
    (area/'results/trial-api-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
