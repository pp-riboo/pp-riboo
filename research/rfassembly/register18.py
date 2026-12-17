"""Input gate and output seals. Real error labels and new camera answers are never used for a choice."""
from pick18 import *
from newsets18 import novel18,NEVER18,BUILT18,rgb18
OUT18=S18/'observed'
PHONE18=S18/'phone-results.json'
DEFECT18=S18/'defects.json'
def setup18():
    plan=choice18()
    assert plan['input']['policy']==CONFIG18 and fixed16()['transfer']=='joint'
    assert len(novel18())==48
    return dict(training=training18(),choice=sha09(OPTIONS18),winner=plan['selected'],codes={k:sha09(A/k)for k in (
         'plan18.py','newsets18.py','register18.py','testposes18.py','defects18.py','measure18.py','physical18.py','pick18.py','protocol18.json')},
         phone=sha09(CHOICE18),fresh=sha09(NEVER18),baseline=sha09(LOCK16),frozen_error=sha09(SEAL12),
         historical=sha09(PHY16),flags={k:plan['report'][k]['gate']['cut']for k in REGIME18},methods=['v12','v18'],
         trust='Apply no flags as part clearance. Calibration is a guide-quality indicator only. Predictions preserve all examples including uncertain ones for grading. No model rollout here.')
@lru_cache(1)
def sealed18():
    q=read09(LOCK18)
    assert q==setup18()
    return q
def names18():
    return ['phone-'+s for s in subset18()]+['pair']+['real-'+s for s in FAMILIES12]+[f'new-{i:02}'for i in range(len(novel18()))]
def dest18(name):
    assert name in names18()
    return OUT18/(name+'.npz')
def saved18(name):
    q=dest18(name);stamp=q.with_suffix('.json')
    if not stamp.is_file():return False
    assert read09(stamp)==dict(choice=sha09(LOCK18),tag=name,data=sha09(q))
    return True
def keep18(name,data):
    assert not INFER18.exists()and not (IM18/'truth.json').exists()
    p=dest18(name);p.parent.mkdir(exist_ok=True)
    assert all(np.isfinite(v).all()for v in data.values())
    if not p.exists():
        with p.open('xb')as f:np.savez(f,**data)
    else:
        with np.load(p,allow_pickle=False)as z:
            assert set(z.files)==set(data)
            for k,v in data.items():np.testing.assert_allclose(v,z[k],rtol=.001,atol=.002)
    frozen_file(p.with_suffix('.json'),dict(choice=sha09(LOCK18),tag=name,data=sha09(p)))
def result18():
    sealed18()
    assert all(saved18(k)for k in names18())
    return dict(choice=sha09(LOCK18),numeric={k:sha09(dest18(k))for k in names18()},fresh_sources=sha09(BUILT18/'ledger.json'),inputs=sha09(IM18/'test.json'))
def after18():
    assert read09(INFER18)==result18()
    return sealed18()
def response18(name):
    assert saved18(name)and read09(INFER18)['numeric'][name]==sha09(dest18(name))
    return unpack18(dest18(name))
if __name__=='__main__':
    if '--lock'in sys.argv:
        assert not (IM18/'test.json').exists()and not INFER18.exists()and not BUILT18.exists()
        frozen_file(LOCK18,setup18())
        print('before new evaluations',sealed18()['winner'],sha09(LOCK18))
    if '--finish'in sys.argv:
        assert not (IM18/'truth.json').exists()
        frozen_file(INFER18,result18());print('stored',len(names18()),sha09(INFER18))
