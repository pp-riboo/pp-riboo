"""Guide workflow regressions using the shipped CAD fixtures, not AI accuracy."""
from io import BytesIO
import json
from pathlib import Path
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app

ROOT=Path(__file__).resolve().parents[2]
MEDIA=ROOT/'assets/guides/comet'
PACK=json.loads((MEDIA/'guide.json').read_text(encoding='utf-8'))

@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(database_url=f"sqlite:///{tmp_path/'guide.sqlite3'}",data_dir=tmp_path,enable_fixtures=True))) as c:
        yield c

def start(c,mode='step_by_step',analysis='fixture'):
    r=c.post('/v1/sessions',json={'guide_id':PACK['id'],'mode':mode,'analysis_mode':analysis})
    assert r.status_code==201,r.text
    return r.json()

def inspect(c,state,step,kind='normal',parent=None,auto=False,scenario=None):
    # Match Unity's JPEG upload, then exercise server orientation/metadata normalization.
    data={'session_id':state['id']}
    if not auto:data['step_id']=step['id']
    if parent:data['parent_inspection_id']=parent['id']
    if scenario:data['fixture_scenario']=scenario
    output=BytesIO()
    with Image.open(MEDIA/step[kind]) as im:im.convert('RGB').save(output,format='JPEG',quality=95)
    r=c.post('/v1/inspections',data=data,files={'image':('generated.jpg',output.getvalue(),'image/jpeg')})
    assert r.status_code==201,r.text
    return r.json()

def advance(c,state,result,real=False):
    return c.post(f"/v1/sessions/{state['id']}/"+('advance' if real else 'fixture-advance'),json={'inspection_id':result['id']})

def test_complete_six_step_correction_reinspection_flow(client):
    state=start(client)
    for step in PACK['steps']:
        missing=inspect(client,state,step,'missing',scenario='pass')
        assert missing['status']=='needs_correction',missing
        assert missing['source']=='fixture' and missing['can_advance'] is False
        issue=missing['issues'][0]
        assert issue['model_key']==step['model_key'] and issue['part_ids']==step['part_ids']
        assert issue['bbox']==step['bbox']
        assert advance(client,state,missing).status_code==409
        normal=inspect(client,state,step,parent=missing)
        assert normal['status']=='passed' and normal['parent_inspection_id']==missing['id']
        assert normal['capture_id']!=missing['capture_id'] and normal['can_advance'] is False
        assert advance(client,state,normal,real=True).status_code==409
        r=advance(client,state,normal)
        assert r.status_code==200,r.text
        state=r.json()
        assert state['completed'] is False and state['verified_step_ids']==[]
        assert advance(client,state,normal).status_code==409
    assert state['fixture_completed'] and len(state['fixture_verified_step_ids'])==6

def test_on_demand_skip_recognizes_prepared_photo_without_verifying_gaps(client):
    state=start(client,mode='on_demand')
    assert client.post(f"/v1/sessions/{state['id']}/skip",json={'step_id':'comet-06'}).status_code==200
    step=PACK['steps'][4]
    missing=inspect(client,state,step,'missing',auto=True)
    assert missing['status']=='needs_correction' and missing['step_id']==step['id']
    normal=inspect(client,state,step,parent=missing)
    state=advance(client,state,normal).json()
    assert state['fixture_verified_step_ids']==['comet-05'] and not state['fixture_completed']

def test_real_photo_session_never_uses_generated_fixture_engine(client):
    state=start(client,analysis='real')
    result=inspect(client,state,PACK['steps'][0])
    assert result['source']=='unavailable' and result['status']=='unavailable'
    assert result['can_advance'] is False
    assert advance(client,state,result).status_code in (403,409)
    assert advance(client,state,result,real=True).status_code==409

def test_unrelated_photo_held_and_wrong_stage_held(client):
    state=start(client)
    wrong=PACK['steps'][4].copy();wrong['id']='comet-01'
    result=inspect(client,state,wrong)
    assert result['status']=='uncertain' and not result['can_advance']
    output=BytesIO();Image.new('RGB',(640,640),'red').save(output,format='JPEG')
    r=client.post('/v1/inspections',data={'session_id':state['id']},files={'image':('unknown.jpg',output.getvalue(),'image/jpeg')})
    assert r.status_code==201 and r.json()['status']=='uncertain'

def test_media_and_reviewed_part_bindings(client):
    guide=client.get('/v1/guides/'+PACK['id']).json()
    assert len(guide['steps'])==6 and guide['product_number']=='21340'
    for step in PACK['steps']:
        asset=json.loads((ROOT/f"unity/Assets/Yaneodo/Resources/Lego/{step['model_key']}.json").read_text())
        assert asset['instruction_mapping_reviewed'] is True
        ids={p['id'] for p in asset['parts']}
        assert set(step['part_ids'])<=ids and set(step['assembly_part_ids'])<=ids
        for key,ids in [('repair',step['part_ids']),('assemble',step['assembly_part_ids'])]:
            assert set(next(m for m in asset['motions'] if m['key']==key)['part_ids'])==set(ids)
        for name in ('normal','missing','video'):
            r=client.get('/v1/guide-media/comet/'+step[name]);assert r.status_code==200
    assert client.get('/v1/guide-media/comet/guide.json').status_code==404
