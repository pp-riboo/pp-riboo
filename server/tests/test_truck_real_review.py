"""Integration boundary tests; these mocks are not recognition accuracy tests."""
import json
from types import SimpleNamespace
from pathlib import Path
import pytest
from fastapi import HTTPException
from app.config import Settings
from app.guide39 import _infer

@pytest.mark.parametrize('mutation',[{}, {'category':'normal'}, {'can_advance':True}, {'error_score':float('nan')}, {'correction':{'expected_part_id':'91988'}}, {'model_key':'truck31146-step-02'}])
def test_review_cannot_turn_into_approved_repair(tmp_path,monkeypatch,mutation):
    monkeypatch.setattr(Path,'is_file',lambda self:True)
    def run(command,**kwargs):
        record=dict(source='model',model_key='truck31146-real-review',category='uncertain',error_score=.75,
                    can_advance=False,real_photo_validated=False,correction=None,bbox=None,part_matches=[])
        record.update(mutation)
        Path(command[command.index('--output')+1]).write_text(json.dumps(record),encoding='utf-8')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('app.guide39.subprocess.run',run)
    settings=Settings('sqlite://',tmp_path,enable_guide_assist=True)
    if mutation:
        with pytest.raises(HTTPException) as exc:_infer(settings,b'contract-only','assist','truck31146-real-review')
        assert exc.value.status_code==503
    else:
        assert _infer(settings,b'contract-only','assist','truck31146-real-review')['category']=='uncertain'
    assert not list(tmp_path.rglob('photo.jpg'))
