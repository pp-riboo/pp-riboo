import pytest
from fastapi import HTTPException
from app.guide39 import checked_site_result


KEY = 'truck31146-step-11'

def observation():
    return dict(source='model', model_key=KEY, model_version='truck-step61', category='missing',
                reason='expected triangles absent', real_photo_validated=False, can_advance=False,
                bbox=dict(x=.1, y=.2, width=.1, height=.2),
                correction=dict(slot='wedge11', basis='reviewed_site_comparison',
                                model_key='truck31146-repair-11', animation_key='assemble',
                                part_ids=['s11-gray-left','s11-gray-right']))


def test_missing_and_offset_have_different_motions():
    result=observation()
    assert checked_site_result(result, KEY)['correction']['slot']=='wedge11'
    result['category']='misplaced'
    with pytest.raises(HTTPException): checked_site_result(result,KEY)
    result['correction'].update(slot='plate11',animation_key='seat-long-plate',part_ids=['s11-long-plate'])
    assert checked_site_result(result, KEY)['correction']['slot']=='plate11'


@pytest.mark.parametrize('update', [
    dict(model_key='truck31146-step-40'), dict(can_advance=True),
    dict(bbox=None),dict(bbox=dict(x=0,y=.9,width=.1,height=.2)),
    dict(category='normal'),dict(category='uncertain'),dict(source='fixture'),
    dict(category='normal',bbox=None,correction=None),dict(correction=None),
])
def test_unbound_response_cannot_authorize_correction(update):
    result=observation()
    result.update(update)
    with pytest.raises(HTTPException):
        checked_site_result(result, KEY)
