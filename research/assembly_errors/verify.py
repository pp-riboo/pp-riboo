"""Verify participant/state coverage, saved predictions, and actual local inference."""
from pathlib import Path
from collections import Counter
import hashlib
import importlib.util
import json
import tempfile
import shutil
from PIL import Image
import torch
from train import metrics

ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'results';rows=json.loads((out/'predictions.json').read_text())
    saved=json.loads((out/'metrics.json').read_text())
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    participant_sets={s:{r['participant'] for r in rows if r['split']==s} for s in ['train','val','test']}
    assert not(participant_sets['train']&participant_sets['val'] or participant_sets['train']&participant_sets['test'] or participant_sets['val']&participant_sets['test'])
    assert len({r['pixel_sha256'] for r in rows})==len(rows)
    for split in participant_sets:
        for state in manifest['expected_state_ids']:
            assert {r['label'] for r in rows if r['split']==split and str(r['expected_state_id'])==state}=={0,1}
    test=[r for r in rows if r['split']=='test']
    recalculated,_=metrics(torch.tensor([r['label'] for r in test]),torch.tensor([r['scores'] for r in test]),saved['normal_threshold'],saved['error_threshold'])
    for key in ['accuracy','balanced_accuracy','macro_f1','coverage','normal_candidate_false_accept_rate']:
        assert abs(recalculated[key]-saved['metrics']['test'][key])<1e-7
    spec=importlib.util.spec_from_file_location('standalone_assembly_predict',ROOT/'predict.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    predictor=module.Predictor(out)
    comparisons=[]
    for label in [0,1]:
        for decision in ['normal_candidate','suspected_error','uncertain']:
            matches=[r for r in test if r['label']==label and r['decision']==decision]
            if not matches:continue
            r=matches[0]
            with Image.open(ROOT/r['path']) as image:
                prediction=predictor.predict(image,str(r['expected_state_id']))
                invalid=predictor.predict(image,'13')
            assert invalid['decision']=='uncertain' and not invalid['scores']
            assert prediction['decision']==r['decision']
            assert prediction['can_advance'] is False and prediction['regions']==[]
            assert isinstance(prediction['reason'],str)
            difference=max(abs(s['score']-v) for s,v in zip(prediction['scores'],r['scores']))
            assert difference<1e-5
            comparisons.append({'path':r['path'],'decision':r['decision'],'max_score_difference':difference})
    with tempfile.TemporaryDirectory(prefix='bundle-integrity-') as temp:
        temp=Path(temp);bad=manifest.copy();bad['checkpoint_sha256']='0'*64
        (temp/'manifest.json').write_text(json.dumps(bad),encoding='utf-8')
        shutil.copyfile(out/manifest['checkpoint'],temp/manifest['checkpoint'])
        try:module.Predictor(temp)
        except ValueError:pass
        else:raise AssertionError('Tampered manifest digest accepted')
    validation_breakdown={}
    for category in sorted({r['source_error_category'] for r in rows if r['split']=='val' and r['label']==1}):
        subset=[r for r in rows if r['split']=='val' and r['source_error_category']==category]
        validation_breakdown[str(category)]={'samples':len(subset),
            'raw_error_recall':sum(r['predicted_label_index']==1 for r in subset)/len(subset),
            'normal_candidate_count':sum(r['decision']=='normal_candidate' for r in subset),
            'decision_counts':dict(Counter(r['decision'] for r in subset))}
    report={'checks':'passed','effective_participants':{s:sorted(v) for s,v in participant_sets.items()},
        'recomputed_test_metrics':recalculated,'sample_inference_comparisons':comparisons,
        'validation_error_subtypes':validation_breakdown,
        'checkpoint_sha256':hashlib.sha256((out/manifest['checkpoint']).read_bytes()).hexdigest(),
        'checkpoint_digest_tamper_rejected':True,'unsupported_state_rejected':True,'approval_enabled':False}
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
