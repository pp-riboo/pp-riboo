"""Search and hint routing contracts; mocked hints are never accuracy results."""
from io import BytesIO
from PIL import Image
import pytest
from fastapi.testclient import TestClient
from app.main import create_app
from app.config import Settings
from app.guide39 import catalog

def picture():
    out=BytesIO();Image.new('RGB',(64,64),'white').save(out,format='PNG');return out.getvalue()

def test_text_number_and_category_search():
    assert [x['id'] for x in catalog('31040')]==['lego-31040-car']
    assert [x['id'] for x in catalog('종이 비행기')]==['paper-plane']
    assert len(catalog(category='origami'))==4
    assert catalog('nonexistent-number-0000')==[]

def test_disabled_photo_assistance_does_not_fabricate_candidates(tmp_path):
    with TestClient(create_app(Settings('sqlite://',tmp_path))) as client:
        assert client.get('/v1/guide-search?q=31146').json()['items'][0]['id']=='lego-31146'
        r=client.post('/v1/guide-search/photo',files={'image':('photo.png',picture(),'image/png')})
        assert r.status_code==503

def test_picture_normalization_and_hint_identity(tmp_path,monkeypatch):
    def infer(settings,data,mode,key):
        with Image.open(BytesIO(data)) as im:assert im.format=='JPEG' and not im.getexif()
        assert mode=='assist' and key=='paper-house-03'
        return dict(source='model',category='uncertain',can_advance=False,model_key=key)
    monkeypatch.setattr('app.guide39.infer',infer)
    with TestClient(create_app(Settings('sqlite://',tmp_path,enable_guide_assist=True))) as client:
        r=client.post('/v1/guide-assist',data={'model_key':'paper-house-03'},files={'image':('photo.png',picture(),'image/png')})
        assert r.status_code==200 and r.json()['can_advance'] is False

def test_production_disallows_local_gpu_route(tmp_path):
    with pytest.raises(ValueError,match='local development'):
        Settings('sqlite://',tmp_path,environment='production',enable_guide_assist=True).validate()
