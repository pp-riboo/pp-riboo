"""Contract tests with explicit fake predictor; NOT model accuracy evaluation."""
from types import SimpleNamespace
from app.omr_corrections import MappedErrorAnalyzer
from app.inference import validate_analysis


def test_new_photo_recomputed_and_no_automatic_approval():
    calls=[]
    def fake(image,step):
        calls.append(image)
        return {'status':'error','error_code':'missing_piece','part_instance_id':'root/7/8','bbox':{'x':.1,'y':.2,'width':.2,'height':.2}} if image==b'TEST_ERROR' else {'status':'normal'}
    binding={'reviewed':True,'code':'missing_piece','message':'TEST ONLY','normal_image_url':None,
             'correction_text':'TEST ONLY','model_key':'candidate-21340','animation_key':'TEST_ONLY', 'part_ids':['root/7/8']}
    adapter=MappedErrorAnalyzer(fake,{('test-step','missing_piece','root/7/8'):binding},'test-only','test-only')
    steps=[SimpleNamespace(id='test-step')]
    first=validate_analysis(adapter.analyze(b'TEST_ERROR','test-step',steps),'test-step',steps,'real')
    assert first.status=='needs_correction' and first.issues[0]['part_ids']==['root/7/8']
    second=adapter.analyze(b'TEST_REPAIRED','test-step',steps)
    assert second.status=='uncertain' and not second.approval_eligible and len(calls)==2


def test_unmapped_error_is_not_given_invented_guidance():
    adapter=MappedErrorAnalyzer(lambda *_:{'status':'error','error_code':'missing_piece','part_instance_id':'unknown'}, {},'test-only','test-only')
    assert adapter.analyze(b'TEST_ONLY','step',[SimpleNamespace(id='step')]).status=='uncertain'
