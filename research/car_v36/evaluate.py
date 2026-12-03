"""Single frozen holdout audit: same images for v35 and v34; hidden omissions separate."""
import sys,json
from PIL import Image
from run import AREA,OUT,ROOT,prepare,read,write,sha
SOURCE=ROOT/"research/car_v36"
def records(split):return [r for r in read(SOURCE/"render-records.json")["records"] if r["split"]==split]
from predict import Predictor
def summarize(rows,key):
    normal=[r for r in rows if r['kind']=='normal'];visible=[r for r in rows if r['visible']];hidden=[r for r in rows if r['kind']!='normal' and not r['visible']]
    missing=lambda r:r[key]['decision'] in ('target_missing','missing_unlocalized')
    return dict(normal_images=len(normal),normal_candidates=sum(r[key]['decision']=='normal_candidate' for r in normal),normal_false_alarms=sum(missing(r) for r in normal),visible_missing_images=len(visible),missing_detected=sum(missing(r) for r in visible),visible_missing_wrong_normal=sum(r[key]['decision']=='normal_candidate' for r in visible),hidden_missing_images=len(hidden),hidden_normal_candidates=sum(r[key]['decision']=='normal_candidate' for r in hidden),uncertain=sum(r[key]['decision']=='uncertain' for r in rows))
if __name__=='__main__':
    assert (OUT/'frozen.json').exists() and not (OUT/'evaluation.json').exists()
    model=Predictor(OUT,'cuda');old=__import__('core').module('old35_eval',ROOT/'research/car_v35/predict.py').Predictor(ROOT/'research/car_v35/results','cuda');data=prepare('test');events=[]
    for i,(r,fraction) in enumerate(zip(records('test'),data['fractions'])):
        with Image.open(SOURCE/r['image']) as im:im=im.convert('RGB')
        from io import BytesIO
        for quality in (95,92):
            buf=BytesIO();im.save(buf,format='JPEG',quality=quality);im=Image.open(BytesIO(buf.getvalue())).convert('RGB')
        a=old.predict(im,20);b=model.predict(im,20)
        events.append(dict(id=r['id'],kind=r['kind'],missing_ids=r['missing_ids'],visible=r['kind']!='normal' and fraction>.001,visible_fraction=fraction,v35=a,v36=b))
        if i%132==0:print('EVAL',i,flush=True)
    result=dict(scope='Held synthetic camera poses for the same CAD; not independent real-photo accuracy',checkpoint_sha256=sha(OUT/'head.pt'),summary={k:summarize(events,k) for k in ('v35','v36')},records=events,test_used_for_selection=False)
    write(OUT/'evaluation.json',result);print(json.dumps(result['summary']))
