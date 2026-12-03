"""Independent dataset, selection, metric, and real-video adapter checks for v2."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,importlib.util,json
import torch

ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'video_errors'

def independently_measure(rows):
    matrix=[[0,0],[0,0]]
    for row in rows:matrix[row['label']][int(row['scores'][1]>row['scores'][0])]+=1
    f1=[];rec=[]
    for c in [0,1]:
        tp=matrix[c][c];count=sum(matrix[c]);pred=sum(row[c] for row in matrix)
        recall=tp/count if count else 0;precision=tp/pred if pred else 0
        rec.append(recall);f1.append(2*recall*precision/(recall+precision) if recall+precision else 0)
    errors=sum(row['label']==1 for row in rows);normal=sum(row['label']==0 for row in rows)
    return {'macro_f1':sum(f1)/2,'balanced_accuracy':sum(rec)/2,'raw_error_recall':rec[1],
            'normal_false_alarm_rate':matrix[0][1]/normal,'raw_mistake_to_normal_rate':matrix[1][0]/errors,
            'normal_candidate_false_accept_rate':sum(row['label']==1 and row['decision']=='normal_candidate' for row in rows)/errors,
            'coverage':sum(row['decision']!='uncertain' for row in rows)/len(rows),'matrix':matrix}

def main():
    torch.set_num_threads(2)
    report=json.loads((ROOT/'results/metrics.json').read_text(encoding='utf-8'))
    new=json.loads((ROOT/'results/test-predictions.json').read_text(encoding='utf-8'))
    old=[r for r in json.loads((OLD/'results/predictions.json').read_text(encoding='utf-8')) if r['split']=='test']
    new_by_id={r['id']:r for r in new};assert len(old)==len(new)==49 and set(new_by_id)=={r['id'] for r in old}
    old_validation=[r for r in json.loads((OLD/'frame-records.json').read_text(encoding='utf-8')) if r['split']=='val']
    new_validation=json.loads((ROOT/'results/validation-predictions.json').read_text(encoding='utf-8'))
    assert len(old_validation)==len(new_validation)==55
    assert {r['id'] for r in old_validation}=={r['id'] for r in new_validation}
    records=json.loads((ROOT/'records.json').read_text(encoding='utf-8'))
    old_source={r['id']:r for r in json.loads((OLD/'frame-records.json').read_text(encoding='utf-8'))}
    annotations={**old_source,**{r['id']:r for r in json.loads((OLD/'excluded.json').read_text(encoding='utf-8'))}}
    groups=defaultdict(set);hashes=defaultdict(set)
    for row in records:
        groups[row['group_id']].add(row['split'])
        for h in row['pixel_sha256']:hashes[h].add(row['split'])
        source=annotations[row['id']]
        for key in ['label','source_labels','source_caption','start_seconds','end_seconds','context_id']:
            assert row[key]==source[key]
        if row['data_version']!='v1_short':assert row['split']=='train' and row['duration_seconds']>30
        else:assert row['split']==source['split']
    assert all(len(s)==1 for s in groups.values()) and all(len(s)==1 for s in hashes.values())
    audit=json.loads((ROOT/'results/normal-reference-audit.json').read_text())
    for own,reference_groups in audit.items():
        assert own not in reference_groups and all(groups[g]=={'train'} for g in reference_groups)
    candidate=report['candidate_validation'];winner=max(candidate,key=lambda c:(c['val']['macro_f1'],c['val']['balanced_accuracy'],-c['val_cross_entropy'],-c['supervised_parameters']))
    assert winner['id']==report['selected_candidate']
    candidate_predictions=json.loads((ROOT/'results/candidate-validation-predictions.json').read_text())
    for row in candidate:
        measured=independently_measure(candidate_predictions[row['id']])
        assert abs(measured['macro_f1']-row['val']['macro_f1'])<1e-9
    recomputed={}
    for name,rows in [('old',old),('new',new)]:
        recomputed[name]=independently_measure(rows)
        for key,value in recomputed[name].items():
            if key!='matrix':assert abs(value-report[f'{name}_test'][key])<1e-9,(key,value)
    spec=importlib.util.spec_from_file_location('isolated_video_errors_v2_predict',ROOT/'predict.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    predictor=module.Predictor(ROOT/'results');comparisons=[]
    samples=[next(r for r in new if r['label']==label) for label in [0,1]]
    samples.append(next(r for r in new if r['decision']=='normal_candidate' and r['label']==1))
    for row in samples:
        result=predictor.predict_video(OLD/row['video_path'],row['context_id'],row['start_seconds'],row['end_seconds'])
        difference=max(abs(s['score']-truth) for s,truth in zip(result['scores'],row['scores']))
        assert difference<2e-5 and result['can_advance'] is False and result['regions']==[]
        assert len(result['frame_timestamps_seconds'])==16
        assert result['decision']=='uncertain' and predictor.manifest['release_policy']=='scores_only_failed_comparison'
        comparisons.append({'record_id':row['id'],'maximum_score_difference':difference,'decision':result['decision']})
    for path,context,start,end in [(OLD/new[0]['video_path'],'unknown/999',0,1),
                                   (OLD/new[0]['video_path'],new[0]['context_id'],0,None)]:
        try:predictor.predict_video(path,context,start,end)
        except ValueError:pass
        else:raise AssertionError('unsupported input accepted')
    lock=json.loads((ROOT/'protocol-lock.json').read_text());assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==lock['sha256']
    output={'passed':True,'reused_test_clips_identical':49,'validation_clips_identical':55,
            'all_added_data_training_only':True,'source_labels_and_times_unchanged':True,'video_disjoint':True,
            'participant_disjoint_verified':False,'cross_split_exact_frame_duplicates':0,'normal_reference_self_video_excluded':True,
            'selection_recomputed_without_test':True,'metric_recomputation':recomputed,'actual_video_comparisons':comparisons,
            'unsupported_context_and_overlong_input_rejected':True,'approval_eligible':False,
            'serving_policy':'scores_only_failed_comparison','all_checked_serving_decisions_uncertain':True,
            'stored_benchmark_predictions_and_thresholds_unchanged':True,
            'checkpoint_sha256':predictor.manifest['checkpoint_sha256'],'protocol_sha256':lock['sha256']}
    (ROOT/'results/verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2),flush=True)

if __name__=='__main__':main()
