"""Read saved predictions independently; smoke inference uses fit images only."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]

def main():
    torch.set_num_threads(2)
    output=ROOT/'results'
    report=json.loads((output/'evaluation.json').read_text(encoding='utf-8'))
    split=json.loads((output/'split.json').read_text())
    old_split=json.loads((ROOT.parent/'lego_mad_v2/results/split.json').read_text())
    for category in old_split:
        for group,paths in old_split[category].items():
            assert split[category][group]==[str((ROOT.parent/'lego_mad_v2'/path).relative_to(PROJECT)) for path in paths]
    for category in ('Scorpion','Unicorn'):
        normals=sorted((ROOT/'real/MAD-Real'/category/'train/good').glob('*.jpg'),key=lambda p:int(p.stem))
        assert split[category]['calibration']==[str(path.relative_to(PROJECT)) for path in normals[-10:]]
        assert split[category]['fit']==[str(path.relative_to(PROJECT)) for path in normals[:-10]]
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'))
    registration=json.loads((output/'confirmation-started.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==registration['protocol_sha256']
    assert hashlib.sha256((ROOT/'predict.py').read_bytes()).hexdigest()==registration['predictor_sha256']
    assert hashlib.sha256((output/manifest['checkpoint']).read_bytes()).hexdigest()==manifest['checkpoint_sha256']==registration['checkpoint_sha256']
    comparison={}
    for category,methods in report['per_category'].items():
        rows=[row for row in report['rows'] if row['category']==category]
        comparison[category]={}
        for method,expected in methods.items():
            positive=[r['methods'][method]['distance'] for r in rows if r['label']]
            negative=[r['methods'][method]['distance'] for r in rows if not r['label']]
            actual_auc=sum((p>n)+.5*(p==n) for p in positive for n in negative)/(len(positive)*len(negative))
            cm=np.zeros((2,2),dtype=int)
            for row in rows:
                value=row['methods'][method]
                cm[int(row['label']),int(value['distance']>value['threshold'])]+=1
            tn,fp,fn,tp=cm.ravel().tolist()
            f1=2*tp/max(1,2*tp+fp+fn)
            coverage=sum(r['methods'][method]['decision']!='uncertain' for r in rows)/len(rows)
            assert abs(actual_auc-expected['image_auroc'])<1e-12
            assert cm.tolist()==expected['raw_confusion_rows_truth_columns_pred']
            assert abs(f1-expected['error_f1'])<1e-12 and abs(coverage-expected['coverage'])<1e-12
            comparison[category][method]={'auroc':actual_auc,'error_f1':f1,'coverage':coverage}
    spec=importlib.util.spec_from_file_location('isolated_mad_v3',ROOT/'predict.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    predictor=module.Predictor(output)
    fit_report=json.loads((output/'fit-report.json').read_text())
    smoke=[]
    for category in manifest['expected_state_ids']:
        assert len(predictor.bundle['categories'][category]['references'])==len(split[category]['fit'])
        for method,scores in fit_report[category]['calibration_scores'].items():
            assert abs(float(np.quantile(scores,.95))-predictor.bundle['categories'][category]['thresholds'][method])<1e-12
        path=PROJECT/split[category]['fit'][0]
        with Image.open(path) as image:result=predictor.predict(image,category)
        assert result['decision']=='uncertain' and result['regions']==[]
        assert all(0<=score['score']<=1 for score in result['scores'])
        smoke.append({'category':category,'image':str(path.relative_to(PROJECT)),'result':result})
    try:
        predictor.predict(Image.new('RGB',(256,256)), 'unregistered')
        raise AssertionError('Invalid category accepted')
    except ValueError:pass
    verified={'passed':True,'old_fit_cal_test_unchanged':True,'new_fit_cal_rule_verified':True,
        'protocol_and_code_hash_unchanged_since_evaluation_start':True,'checkpoint_sha256_verified':True,
        'recomputed_saved_metrics':comparison,'inference_smoke_scope':'fit-only; no new test inference repeat',
        'fit_image_smoke':smoke,'invalid_category_rejected':True,'approval_eligible':False}
    (output/'verification.json').write_text(json.dumps(verified,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'categories':len(smoke),'all_fit_image_decisions':'uncertain'},indent=2))

if __name__=='__main__':main()
