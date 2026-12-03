"""Pose job contracts only; fixtures are not AI accuracy measurements."""
from copy import deepcopy
from pathlib import Path
import hashlib,json,threading
import pytest
from fastapi import HTTPException
from app.photo_alignment import Jobs,validate_pose,ROOT
from app.config import Settings

KEY='car-step-21'
DIGEST=hashlib.sha256((ROOT/'unity/Assets/Yaneodo/Resources/Lego'/f'{KEY}.json').read_bytes()).hexdigest()

def candidate():
    return dict(schema_version=1,model_key=KEY,asset_sha256=DIGEST,status='candidate',can_advance=False,
                width=640,height=480,center=[0,0,0],diameter=.1,rotation=[1,0,0,0,1,0,0,0,1],
                translation=[0,0,2],intrinsic=[600,0,320,0,600,240,0,0,1])

def test_pose_is_not_an_approval_and_is_bound_to_asset():
    p=candidate();assert validate_pose(p,KEY,DIGEST)==p
    for field,value in [('can_advance',True),('model_key','other'),('asset_sha256','0'*64),('diameter',float('nan'))]:
        q=deepcopy(p);q[field]=value
        with pytest.raises(ValueError):validate_pose(q,KEY,DIGEST)

@pytest.mark.parametrize('r',[[1,0,0,0,1,0,0,0,-1],[2,0,0,0,1,0,0,0,1],[1,0,0,0,1,0,0,0,float('nan')]])
def test_bad_rotation_rejected(r):
    p=candidate();p['rotation']=r
    with pytest.raises(ValueError):validate_pose(p,KEY)

def test_rejected_pose_has_no_fabricated_transform():
    p=candidate();p.update(status='manual_required',rotation=[],translation=[],intrinsic=[])
    assert validate_pose(p,KEY,DIGEST)['rotation']==[]

@pytest.mark.parametrize('fail',[False,True])
def test_job_cleanup_and_no_approval_on_success_or_failure(tmp_path,fail):
    def run(path,key,out):
        assert path.read_bytes()==b'normalized image'
        out.write_text('{}')
        if fail:raise RuntimeError('private diagnostic excluded')
        return candidate()
    jobs=Jobs(tmp_path,run);job=jobs.submit(b'normalized image',KEY);jobs.pool.shutdown(wait=True)
    result=jobs.get(job['id']);assert result['state']==('failed' if fail else 'complete')
    assert not list(tmp_path.iterdir())
    if not fail:assert result['pose']['can_advance'] is False
    assert 'private diagnostic' not in json.dumps(result)

def test_queue_is_bounded_and_paths_cannot_escape(tmp_path):
    release=threading.Event()
    def run(*args):release.wait(3);return candidate()
    jobs=Jobs(tmp_path,run)
    try:
        with pytest.raises(HTTPException) as err:jobs.submit(b'x','../secret')
        assert err.value.status_code==422 and not list(tmp_path.iterdir())
        jobs.submit(b'x',KEY);jobs.submit(b'x',KEY)
        with pytest.raises(HTTPException) as err:jobs.submit(b'x',KEY)
        assert err.value.status_code==429
    finally:release.set();jobs.pool.shutdown(wait=True)
    assert not list(tmp_path.iterdir())

def test_local_experiment_cannot_be_enabled_in_production(tmp_path):
    with pytest.raises(ValueError,match='local development'):
        Settings(database_url='sqlite://',data_dir=tmp_path,environment='production',enable_photo_alignment=True).validate()
