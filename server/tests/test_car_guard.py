"""Safety contracts; mocked decisions test routing, never model accuracy."""
from io import BytesIO
from types import SimpleNamespace
from PIL import Image
import pytest
from app.car_ai import CarAIAnalyzer
from app.config import Settings

class Stub:
    meta={'model_version':'car-v35-residual-guard','data_version':'test'}
    def __init__(self,decision):self.decision=decision
    def predict(self,image,stage):return self.decision

def analyze(prediction):
    out=BytesIO();Image.new('RGB',(64,64),'white').save(out,format='JPEG')
    adapter=CarAIAnalyzer(predictor=Stub(prediction),version='v35')
    return adapter.analyze(out.getvalue(),'car-21',[SimpleNamespace(id='car-21')])

def test_unknown_missing_part_never_receives_default_wheel_repair():
    result=analyze(dict(decision='missing_unlocalized',bbox=dict(x=.1,y=.1,width=.2,height=.2)))
    assert result.status=='uncertain' and result.issues==[] and not result.approval_eligible
    assert '누락' in result.reason

def test_real_normal_candidate_still_requires_validation_for_verified_approval():
    result=analyze(dict(decision='normal_candidate'))
    assert result.status=='passed' and not result.approval_eligible

def test_inherited_model_is_reported_without_claiming_new_training():
    result=analyze(dict(decision='uncertain',decision_model_version='car-v33',decision_data_version='legacy'))
    assert result.model_version=='car-v33' and result.data_version=='legacy'

def test_unknown_bundle_version_rejected():
    with pytest.raises(ValueError):CarAIAnalyzer(version='arbitrary')
