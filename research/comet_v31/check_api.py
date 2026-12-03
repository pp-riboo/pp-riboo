"""Exercise the actual local model API; input truth is never sent to inference."""
from pathlib import Path
from io import BytesIO
import json,hashlib
import httpx
from PIL import Image
area=Path(__file__).resolve().parent;root=area.parents[1]
client=httpx.Client(base_url='http://127.0.0.1:8031',timeout=60)
cases=[dict(id='normal-neural',step='comet-01',file='renders/dev-s1-v08-normal.png'),
       dict(id='missing-front',step='comet-05',file='renders/dev-s5-v08-target.png'),
       dict(id='corrected-front',step='comet-05',file='renders/dev-s5-v08-normal.png'),
       dict(id='missing-oblique',step='comet-05',file='renders/dev-s5-v14-target.png')]
report=[];state=client.post('/v1/sessions',json={'guide_id':'lego-21340-comet','analysis_mode':'real'}).json();parent=None
for case in cases:
    if not parent or parent['step_id']!=case['step']:
        client.post(f"/v1/sessions/{state['id']}/skip",json={'step_id':case['step']}).raise_for_status();parent=None
    with Image.open(area/case['file']) as im:
        out=BytesIO();im.convert('RGB').save(out,format='JPEG',quality=95)
    data={'session_id':state['id'],'step_id':case['step'],'input_origin':'diagnostic_synthetic'}
    if parent:data['parent_inspection_id']=parent['id']
    response=client.post('/v1/inspections',data=data,files={'image':('photo.jpg',out.getvalue(),'image/jpeg')});response.raise_for_status();r=response.json()
    assert r['source']=='model' and not r['can_advance']
    denied=client.post(f"/v1/sessions/{state['id']}/advance",json={'inspection_id':r['id']});assert denied.status_code==409
    report.append(dict(case=case['id'],origin='synthetic_development',status=r['status'],source=r['source'],model_version=r['model_version'],can_advance=r['can_advance'],part_ids=r['issues'][0]['part_ids'] if r['issues'] else [],new_capture=parent is None or parent['capture_id']!=r['capture_id'],reinspection=parent is not None,advance_http=denied.status_code))
    parent=r
for case in json.loads((area/'photo-evaluation-plan.json').read_text())['records']:
    client.post(f"/v1/sessions/{state['id']}/skip",json={'step_id':'comet-06'}).raise_for_status()
    with Image.open(area/'public'/f"{case['id']}.jpg") as im:
        im=im.convert('RGB');w,h=im.size;a,b,c,d=case['crop'];im=im.crop((round(a*w),round(b*h),round(c*w),round(d*h)));out=BytesIO();im.save(out,format='JPEG',quality=95)
    response=client.post('/v1/inspections',data={'session_id':state['id'],'step_id':'comet-06','input_origin':'camera'},files={'image':('public-photo.jpg',out.getvalue(),'image/jpeg')});response.raise_for_status();r=response.json()
    assert r['source']=='model' and not r['can_advance']
    report.append(dict(case=case['id'],origin='public_review_photo',expected=case['expected'],status=r['status'],source=r['source'],can_advance=r['can_advance']))
(area/'results/api-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
