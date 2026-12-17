"""Seal camera, mask and physical-transfer hypotheses before new evaluation images are passed into any encoder."""
from range15 import *
from real12 import BOUND12,FRAMES12,setting12,FAMILIES12,RPRED12
EVAL15=S15/'inference'
FRESH15=S15/'phone-results.json'
PHYS15=S15/'mixed-results.json'
NAMES15=('previous','special','unmodified','image','target')
REPLAY15=('image_free','target_limited','target_free')
def pick15():
    info=read09(CHOICE15)
    assert read09(REG15)['plan']==tag15() and info['source']==sha09(REG15)
    assert info['chosen']==max(info['dev'],key=lambda k:info['dev'][k]['utility'])
    assert read09(BOUND12)==setting12()
    files=['lock15','phone15','library15','pictures15','features15','prompt15','train15','freepose15','lens15','lensdev15','range15',
         'predict15','mixed15','grade15','mixedgrade15','real12','lock12','realgrade12','correspond12','finepose12','outcome12']
    return dict(scope=sha09(A/'protocol15.json'),src={k:sha09(A/(k+'.py'))for k in files},
        public=sha09(BOOK15),images=sha09(IMG15/'images.json'),training=learnset15(),
        heads={k:hist15(k)['best']['sha256']for k in METHOD15},
        dev={k:sha09(S15/k)for k in ['camera-dev.json','pose_dev/scores.json','intrinsic-prior.json','range/from-train.json','range/choice.json']},
        foreground='target',camera='target_free',ranges=info['chosen'],
        alternatives=list(NAMES15),secondary=list(REPLAY15),decision=sha09(SEAL12),historic=sha09(RPRED12),
        transfer=dict(mode=decision12()['chosen'],assets=sha09(FRAMES12),groups=FAMILIES12,
          limit='Crop and projection model retained from v12. No phone calibration assumed for different lenses. Inference never loads reference masks, extrinsics or depth. Slot-level predictions are hypotheses only.'),
        experiments=['204 distinct fresh later smartphone captures. Compare five segmentation routes. Primary angle error <15 degrees AND silhouette IoU >=.75. Separately report surface reprojection and 3D mean distance.',
          'Same 204 RGB with synthetic stripe occlusion, measured separately. No input geometry labels.',
          '102 two-image montages, change only the requested geometry. Require both answers IoU >.50.',
          'Historical public reference-only mixed physical error comparison. Reuse all selected v12 thresholds and do not adapt a cutoff on the audit.'])
@lru_cache(1)
def locked15():
    r=read09(LOCK15);assert r==pick15()
    return r
def capture_file15(tag):
    assert re.fullmatch('[a-zA-Z0-9_-]+',tag)
    return EVAL15/(tag+'.npz')
def keep15(tag,items):
    p=capture_file15(tag)
    assert all(np.isfinite(v).all()for v in items.values())
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        with np.load(p,allow_pickle=False)as q:
            assert set(items)==set(q.files)
            for k,r in items.items():np.testing.assert_allclose(q[k],r,atol=.002,rtol=.001)
    else:
        with p.open('xb')as f:np.savez(f,**items)
    frozen_file(p.with_suffix('.json'),dict(key=tag,input=sha09(LOCK15),file=sha09(p)))
def cached15(tag):
    p=capture_file15(tag);q=p.with_suffix('.json')
    if not q.is_file():return False
    assert read09(q)==dict(key=tag,input=sha09(LOCK15),file=sha09(p))
    return True
def expected15():
    return ['pair','cover','raw']+['phone-'+n for n in sorted(verified15()['images'])]+['object-'+n for n in FAMILIES12]
def bundle_mark15():
    locked15()
    assert all(cached15(tag)for tag in expected15())
    return dict(settings=sha09(LOCK15),files={tag:sha09(capture_file15(tag))for tag in expected15()},
      encoded=sha09(FEAT15/'test.json'),models=sha09(REF15/'test.json'))
def seal15():
    assert not (IMG15/'truth.json').exists()
    frozen_file(PRED15,bundle_mark15())
    print('sealed',len(expected15()),sha09(PRED15))
def after15():
    assert read09(PRED15)==bundle_mark15()
    return locked15()
def recorded15(tag):
    p=capture_file15(tag)
    assert read09(PRED15)['files'][tag]==sha09(p)
    with np.load(p,allow_pickle=False)as data:return dict(data)
if __name__=='__main__':
    if '--lock'in sys.argv:
        assert not (IMG15/'truth.json').exists()and not PRED15.exists()
        frozen_file(LOCK15,pick15())
        print('choice',locked15()['ranges'],sha09(LOCK15))
    if '--seal'in sys.argv:seal15()
