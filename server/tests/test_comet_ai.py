"""Actual neural inference and approval boundaries; no fabricated runtime answers."""
from pathlib import Path
from io import BytesIO
import json
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app
from app.comet_ai import CometAIAnalyzer,approval_release_valid
ROOT=Path(__file__).resolve().parents[2]

@pytest.fixture(scope='module')
def analyzer():
    a=CometAIAnalyzer();a.load();return a

@pytest.fixture
def client(tmp_path,analyzer):
    settings=Settings(database_url=f"sqlite:///{tmp_path/'ai.sqlite3'}",data_dir=tmp_path,enable_comet_ai=True)
    app=create_app(settings);app.state.real_analyzer=analyzer
    with TestClient(app) as c:yield c

def session(c,step,progression='verified'):
    r=c.post('/v1/sessions',json={'guide_id':'lego-21340-comet','analysis_mode':'real','progression':progression});assert r.status_code==201
    state=r.json();r=c.post(f"/v1/sessions/{state['id']}/skip",json={'step_id':step});assert r.status_code==200;return state

def photo(c,state,step,filename,parent=None,origin='diagnostic_synthetic'):
    with Image.open(ROOT/'research/comet_v31/renders'/filename) as im:
        out=BytesIO();im.convert('RGB').save(out,format='JPEG',quality=95)
    data={'session_id':state['id'],'step_id':step,'input_origin':origin}
    if parent:data['parent_inspection_id']=parent['id']
    r=c.post('/v1/inspections',data=data,files={'image':('image.jpg',out.getvalue(),'image/jpeg')})
    assert r.status_code==201,r.text
    return r.json()

def test_actual_model_correct_part_then_new_normal_is_not_auto_approved(client):
    state=session(client,'comet-05')
    error=photo(client,state,'comet-05','dev-s5-v08-target.png')
    assert error['source']=='model' and error['status']=='needs_correction'
    assert error['model_version']=='comet-v31'
    issue=error['issues'][0]
    assert issue['part_ids']==['root/6/177/22'] and issue['model_key']=='comet-step-05' and issue['animation_key']=='repair'
    assert '[합성 입력 AI 시험]' in error['reason']
    normal=photo(client,state,'comet-05','dev-s5-v08-normal.png',parent=error)
    assert normal['status'] in ('passed','uncertain') and not normal['issues']
    assert normal['capture_id']!=error['capture_id'] and normal['parent_inspection_id']==error['id']
    assert normal['can_advance'] is False
    assert client.post(f"/v1/sessions/{state['id']}/advance",json={'inspection_id':normal['id']}).status_code==409

def test_changed_view_is_reinferred_and_bound_to_same_reviewed_part(client):
    state=session(client,'comet-05')
    a=photo(client,state,'comet-05','dev-s5-v08-target.png')
    b=photo(client,state,'comet-05','dev-s5-v14-target.png',parent=a)
    assert a['status']==b['status']=='needs_correction'
    assert a['issues'][0]['part_ids']==b['issues'][0]['part_ids']
    assert a['issues'][0]['bbox']!=b['issues'][0]['bbox']

def test_model_normal_candidate_still_requires_independent_real_release(client):
    state=session(client,'comet-01')
    result=photo(client,state,'comet-01','dev-s1-v08-normal.png',origin='camera')
    assert result['source']=='model' and result['status']=='passed' and not result['can_advance']
    assert client.post(f"/v1/sessions/{state['id']}/advance",json={'inspection_id':result['id']}).status_code==409
    assert not result['can_trial_advance']
    assert client.post(f"/v1/sessions/{state['id']}/trial-advance",json={'inspection_id':result['id']}).status_code==403


@pytest.mark.parametrize('origin',['camera','diagnostic_synthetic'])
def test_actual_normal_model_advances_trial_only_once(client,origin):
    state=session(client,'comet-01','model_trial')
    result=photo(client,state,'comet-01','dev-s1-v08-normal.png',origin=origin)
    assert result['source']=='model' and result['status']=='passed'
    assert result['can_trial_advance'] and not result['can_advance']
    endpoint=f"/v1/sessions/{state['id']}"
    body={'inspection_id':result['id']}
    assert client.post(endpoint+'/advance',json=body).status_code==409
    assert client.post(endpoint+'/fixture-advance',json=body).status_code==403
    moved=client.post(endpoint+'/trial-advance',json=body)
    assert moved.status_code==200,moved.text
    moved=moved.json()
    assert moved['current_step_id']=='comet-02'
    assert moved['model_trial_verified_step_ids']==['comet-01']
    assert moved['verified_step_ids']==moved['fixture_verified_step_ids']==[]
    assert not moved['completed'] and not moved['model_trial_completed']
    assert client.post(endpoint+'/trial-advance',json=body).status_code==409
    assert not client.get('/v1/inspections/'+result['id']).json()['can_trial_advance']


def test_actual_error_and_uncertain_recheck_block_trial_progress(client):
    state=session(client,'comet-05','model_trial')
    error=photo(client,state,'comet-05','dev-s5-v08-target.png')
    recheck=photo(client,state,'comet-05','dev-s5-v08-normal.png',parent=error)
    assert error['status']=='needs_correction' and recheck['status']=='uncertain'
    for result in (error,recheck):
        assert not result['can_trial_advance']
        assert client.post(f"/v1/sessions/{state['id']}/trial-advance",json={'inspection_id':result['id']}).status_code==409
    row=client.get(f"/v1/sessions/{state['id']}").json()
    assert row['current_step_id']=='comet-05' and row['model_trial_verified_step_ids']==[]


def test_trial_cannot_be_requested_for_fixture_session(client):
    assert client.post('/v1/sessions',json={'guide_id':'lego-21340-comet','analysis_mode':'fixture','progression':'model_trial'}).status_code==403

def test_real_request_cannot_override_model_with_fixture_scenario(client):
    state=session(client,'comet-01');out=BytesIO();Image.new('RGB',(320,320),'white').save(out,format='JPEG')
    r=client.post('/v1/inspections',data={'session_id':state['id'],'fixture_scenario':'pass'},files={'image':('x.jpg',out.getvalue(),'image/jpeg')})
    assert r.status_code==422

def test_release_cannot_be_enabled_by_synthetic_metrics_or_boolean(tmp_path):
    meta={'checkpoint_sha256':'a'*64}
    assert not approval_release_valid(tmp_path,meta)
    (tmp_path/'real-photo-release.json').write_text(json.dumps({'reviewed':True,'checkpoint_sha256':'a'*64,'scope':'synthetic'}))
    assert not approval_release_valid(tmp_path,meta)

def test_ambiguous_connectors_do_not_get_specific_part_guidance(client):
    state=session(client,'comet-02')
    result=photo(client,state,'comet-02','dev-s2-v08-target.png')
    assert result['source']=='model' and result['status']=='uncertain' and result['issues']==[]

def test_production_rejects_experimental_comet(tmp_path):
    with pytest.raises(ValueError,match='comet'):
        Settings(database_url='sqlite://',data_dir=tmp_path,environment='production',enable_comet_ai=True).validate()


def test_local_database_upgrade_preserves_existing_session(tmp_path):
    import sqlite3
    dbfile=tmp_path/'legacy.sqlite3'
    settings=Settings(database_url=f'sqlite:///{dbfile}',data_dir=tmp_path)
    with TestClient(create_app(settings)) as c:
        response=c.post('/v1/sessions',json={'guide_id':'lego-21340-comet'})
        assert response.status_code==201
        original=response.json()
    with sqlite3.connect(dbfile) as db:
        for column in ('progression','model_trial_verified_step_ids','model_trial_completed'):
            db.execute(f'ALTER TABLE guide_sessions DROP COLUMN {column}')
    # Upgrade is additive and repeatable; previous records never become trial approvals.
    for _ in range(2):
        with TestClient(create_app(settings)) as c:
            result=c.get('/v1/sessions/'+original['id'])
            assert result.status_code==200
            restored=result.json()
            assert restored==original
