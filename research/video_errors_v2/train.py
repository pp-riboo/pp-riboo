"""Precommitted low-capacity models, validation selection, then one reused-test comparison."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,time,random,copy
import numpy as np
import torch
from torch import nn
from predict import descriptor,design_features,encoder,TemporalHead
from metrics import evaluate,thresholds

ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'video_errors';SEED=20261127

def prototypes(desc,records,train,contexts,exclude_group=None):
    normals=[i for i in train if records[i]['label']==0 and records[i]['group_id']!=exclude_group]
    assert normals
    result=[]
    for context in contexts:
        task=context.split('/')[0]
        task_ids=[i for i in normals if records[i]['task_id']==task]
        assert task_ids
        task_mean=desc[task_ids].mean(0)
        ids=[i for i in task_ids if records[i]['context_id']==context]
        result.append((desc[ids].sum(0)+2*task_mean)/(len(ids)+2) if ids else task_mean)
    return torch.stack(result)

def fit_candidate(spec,desc,records,contexts):
    train=[i for i,r in enumerate(records) if r['split']=='train' and (spec['training_data']=='expanded' or r['data_version']=='v1_short')]
    val=[i for i,r in enumerate(records) if r['split']=='val']
    state={'mode':spec['features'],'raw_mean':desc[train].mean(0),'raw_std':desc[train].std(0).clamp_min(.05)}
    if 'pca' in spec['features']:
        count=8 if 'pca8' in spec['features'] else 16
        normalized=(desc[train]-state['raw_mean'])/state['raw_std']
        state['pca_center']=normalized.mean(0)
        _,_,vh=torch.linalg.svd(normalized-state['pca_center'],full_matrices=False)
        state['pca_components']=vh[:count].clone()
    full_refs=prototypes(desc,records,train,contexts)
    references=full_refs[[contexts.index(r['context_id']) for r in records]].clone()
    ref_audit={}
    for group in sorted({records[i]['group_id'] for i in train}):
        group_refs=prototypes(desc,records,train,contexts,group)
        ids=[i for i in train if records[i]['group_id']==group]
        for i in ids:references[i]=group_refs[contexts.index(records[i]['context_id'])]
        sources=sorted({records[i]['group_id'] for i in train if records[i]['label']==0 and records[i]['group_id']!=group})
        assert group not in sources
        ref_audit[group]=sources
    design=design_features(desc,references,state)
    state['design_mean']=design[train].mean(0);state['design_std']=design[train].std(0).clamp_min(.05)
    x=((design-state['design_mean'])/state['design_std']).double()
    y=torch.tensor([r['label'] for r in records],dtype=torch.float64)
    count=torch.bincount(y[train].long(),minlength=2).double()
    weights=(len(train)/(2*count))[y[train].long()]
    coefficient=torch.zeros(x.shape[1],dtype=torch.float64,requires_grad=True)
    intercept=torch.zeros((),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.LBFGS([coefficient,intercept],lr=1,max_iter=150,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe')
    calls=0
    def closure():
        nonlocal calls
        optimizer.zero_grad();logits=x[train]@coefficient+intercept
        loss=(nn.functional.binary_cross_entropy_with_logits(logits,y[train],reduction='none')*weights).mean()+spec['l2']*coefficient.square().sum()
        loss.backward();calls+=1;return loss
    optimizer.step(closure)
    state.update(coefficient=coefficient.detach().float(),intercept=intercept.detach().float(),references=full_refs,
                 context_ids=contexts,candidate_id=spec['id'],trained_context_ids=sorted({records[i]['context_id'] for i in train}))
    # Only train and validation logits exist at candidate-selection time.
    validation_logits=(x[val]@coefficient.detach()+intercept.detach()).float()
    train_logits=(x[train]@coefficient.detach()+intercept.detach()).float()
    def probs(logits):p=torch.sigmoid(logits);return torch.stack([1-p,p],1)
    vm=evaluate(y[val],probs(validation_logits))[0];tm=evaluate(y[train],probs(train_logits))[0]
    cross_entropy=nn.functional.binary_cross_entropy_with_logits(validation_logits,y[val].float()).item()
    summary={'id':spec['id'],'spec':spec,'train_count':len(train),'train_class_counts':dict(Counter(records[i]['label'] for i in train)),
             'train':tm,'val':vm,'val_cross_entropy':cross_entropy,'supervised_parameters':coefficient.numel()+1,
             'pca_components_parameters':state.get('pca_components',torch.empty(0)).numel(),
             'normal_reference_statistics':full_refs.numel() if 'reference' in spec['features'] else 0,
             'optimizer_closure_calls':calls,'reference_self_video_excluded':True}
    val_probs=probs(validation_logits)
    val_predictions=[{'id':records[i]['id'],'label':records[i]['label'],'scores':val_probs[j].tolist(),
                      'decision':'suspected_error' if val_probs[j,1]>val_probs[j,0] else 'normal_candidate'} for j,i in enumerate(val)]
    return state,summary,ref_audit,val_predictions

def probability(logits,temperature=1.):
    p=torch.sigmoid(logits/temperature);return torch.stack([1-p,p],1)

def bootstrap(old,new,records):
    rng=random.Random(SEED);groups=sorted({r['group_id'] for r in records})
    mapping={g:[i for i,r in enumerate(records) if r['group_id']==g] for g in groups}
    keys=['macro_f1','balanced_accuracy','raw_error_recall','normal_false_alarm_rate','raw_mistake_to_normal_rate',
          'normal_candidate_false_accept_rate','coverage']
    samples={name:{key:[] for key in keys} for name in ['old','new','difference_new_minus_old']};skipped=0
    for _ in range(2000):
        selected=[i for group in rng.choices(groups,k=len(groups)) for i in mapping[group]]
        truth=[records[i]['label'] for i in selected]
        if len(set(truth))!=2:skipped+=1;continue
        reports=[]
        for name,rows in [('old',old),('new',new)]:
            # Decisions already fixed; retain them rather than retuning thresholds.
            report=evaluate(truth,[rows[i]['scores'] for i in selected])[0]
            errors=sum(y==1 for y in truth)
            report['normal_candidate_false_accept_rate']=sum(records[i]['label']==1 and rows[i]['decision']=='normal_candidate' for i in selected)/errors
            report['coverage']=sum(rows[i]['decision']!='uncertain' for i in selected)/len(selected)
            reports.append(report)
            for key in keys:samples[name][key].append(report[key])
        for key in keys:samples['difference_new_minus_old'][key].append(reports[1][key]-reports[0][key])
    return {'method':'Paired original-video cluster bootstrap percentile 95%, 2000 resamples, same selected video clusters for old/new.',
            'seed':SEED,'video_groups':len(groups),'resamples':2000,'valid_resamples':2000-skipped,
            'resamples_missing_a_class':skipped,'intervals':{name:{key:np.quantile(values,[.025,.975]).tolist() for key,values in rows.items()} for name,rows in samples.items()},
            'caveat':'Only eight reused test videos and five errors; participant identity unknown; intervals do not prove unseen participant/work/site generalization.'}

def main():
    immutable_outputs=['metrics.json','selection-before-test.json','test-predictions.json']
    if any((ROOT/'results'/name).exists() for name in immutable_outputs):
        raise RuntimeError('Existing v2 comparison is preserved. Refusing to retrain or overwrite a completed/selected experiment; create a new version with a new protocol instead.')
    started=time.monotonic();torch.set_num_threads(2);torch.manual_seed(SEED)
    protocol=json.loads((ROOT/'protocol.json').read_text());lock=json.loads((ROOT/'protocol-lock.json').read_text())
    assert hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==lock['sha256']
    records=json.loads((ROOT/'records.json').read_text(encoding='utf-8'));cached=torch.load(ROOT/'features.pt',weights_only=True,map_location='cpu')
    assert cached['record_ids']==[r['id'] for r in records]
    desc=descriptor(cached['features']);contexts=sorted({r['context_id'] for r in records if r['split']=='train'})
    assert all(r['context_id'] in contexts for r in records)
    out=ROOT/'results';out.mkdir(exist_ok=True);(out/'candidates').mkdir(exist_ok=True)
    candidates=[];states=[];audits=[];validation_predictions={}
    for spec in protocol['candidates']:
        state,summary,audit,validation_rows=fit_candidate(spec,desc,records,contexts)
        candidates.append(summary);states.append(state);audits.append(audit)
        validation_predictions[spec['id']]=validation_rows
        torch.save(state,out/'candidates'/f"{spec['id']}.pt")
        print(json.dumps({'candidate':summary['id'],'parameters':summary['supervised_parameters'],
                          'train_f1':summary['train']['macro_f1'],'val_f1':summary['val']['macro_f1'],
                          'val_error_recall':summary['val']['raw_error_recall']},ensure_ascii=False),flush=True)
    winner=max(range(len(candidates)),key=lambda i:(candidates[i]['val']['macro_f1'],candidates[i]['val']['balanced_accuracy'],
                -candidates[i]['val_cross_entropy'],-candidates[i]['supervised_parameters']))
    selected=states[winner];summary=candidates[winner]
    (out/'candidate-validation.json').write_text(json.dumps(candidates,indent=2),encoding='utf-8')
    (out/'candidate-validation-predictions.json').write_text(json.dumps(validation_predictions,indent=2),encoding='utf-8')
    (out/'selection-before-test.json').write_text(json.dumps({'selected_id':summary['id'],'winner_index':winner,
        'protocol_sha256':lock['sha256'],'criterion':protocol['selection'],'test_scored_yet':False},indent=2),encoding='utf-8')
    (out/'normal-reference-audit.json').write_text(json.dumps(audits[winner],indent=2),encoding='utf-8')
    references=selected['references'][[contexts.index(r['context_id']) for r in records]]
    design=design_features(desc,references,selected)
    x=(design-selected['design_mean'])/selected['design_std']
    logits=x@selected['coefficient']+selected['intercept'];truth=torch.tensor([r['label'] for r in records])
    val=[i for i,r in enumerate(records) if r['split']=='val'];test=[i for i,r in enumerate(records) if r['split']=='test']
    temperature=min([.5,.75,1.,1.5,2.,3.,4.],key=lambda t:nn.functional.binary_cross_entropy_with_logits(logits[val]/t,truth[val].float()).item())
    probs=probability(logits,temperature);normal_t,error_t=thresholds(truth[val],probs[val])
    selected.update(temperature=temperature,normal_threshold=normal_t,error_threshold=error_t)
    val_metrics,val_decisions=evaluate(truth[val],probs[val],normal_t,error_t)
    # First and only candidate test scoring: selected model, after validation decision.
    test_metrics,test_decisions=evaluate(truth[test],probs[test],normal_t,error_t)
    old_predictions=json.loads((OLD/'results/predictions.json').read_text(encoding='utf-8'))
    old_by_id={r['id']:r for r in old_predictions};test_records=[records[i] for i in test]
    old_test=[old_by_id[r['id']] for r in test_records]
    assert len(test)==49 and {r['id'] for r in old_test}=={r['id'] for r in old_predictions if r['split']=='test'}
    old_results=json.loads((OLD/'results/metrics.json').read_text())
    old_metrics=evaluate(truth[test],[r['scores'] for r in old_test],old_results['normal_threshold'],old_results['error_threshold'])[0]
    new_test=[{**records[i],'scores':probs[i].tolist(),'decision':decision,'predicted_label_index':int(probs[i,1]>probs[i,0])} for i,decision in zip(test,test_decisions)]
    task_results={}
    for task in sorted({r['task_id'] for r in test_records}):
        indices=[i for i,r in enumerate(test_records) if r['task_id']==task]
        task_results[task]={}
        for name,predictions,nt,et in [('old',old_test,old_results['normal_threshold'],old_results['error_threshold']),('new',new_test,normal_t,error_t)]:
            result=evaluate([test_records[i]['label'] for i in indices],[predictions[i]['scores'] for i in indices],nt,et)[0]
            if len({test_records[i]['label'] for i in indices})<2:result['macro_f1']=None;result['balanced_accuracy']=None
            task_results[task][name]=result
    boot=bootstrap(old_test,new_test,test_records)
    network=encoder();weights=torch.load(ROOT.parent/'torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth',weights_only=True,map_location='cpu')
    network.load_state_dict({k:v for k,v in weights.items() if not k.startswith('classifier.')});selected['encoder']=network.state_dict()
    served_contexts=selected['trained_context_ids']
    selected['references']=selected['references'][[contexts.index(c) for c in served_contexts]]
    selected['context_ids']=served_contexts
    selected.update(classes=['normal','mistake'],frames=16,approval_eligible=False,protocol_sha256=lock['sha256'])
    checkpoint=out/'egooops-video-v2.pt';torch.save(selected,checkpoint)
    old_parameter_count=sum(p.numel() for p in TemporalHead(29).parameters())
    report={'evaluation_status':'Reused previously inspected 49-clip benchmark; NOT a new blind independent test.',
            'selected_candidate':summary['id'],'candidate_validation':candidates,'calibrated_validation':val_metrics,
            'old_test':old_metrics,'new_test':test_metrics,'task_breakdown':task_results,'paired_video_bootstrap':boot,
            'old_supervised_parameters':old_parameter_count,'new_supervised_parameters':summary['supervised_parameters'],
            'additional_fitted_statistics':{'pca_coefficients':summary['pca_components_parameters'],'normal_reference_values':summary['normal_reference_statistics']},
            'temperature':temperature,'normal_threshold':normal_t,'error_threshold':error_t,'data_report':json.loads((ROOT/'data-report.json').read_text()),
            'protocol_sha256':lock['sha256'],'elapsed_training_seconds':time.monotonic()-started,'approval_eligible':False,
            'test_driven_tuning_after_comparison':False}
    manifest={'id':'egooops-video-v2','title':'영상 실수 개선 연구 모델 — EgoOops v2','domain':'egooops_procedural_clips',
              'input_type':'video','task_kind':'clip_error_classification','context_ids':served_contexts,
              'model_version':'egooops-regularized-v2-20261127','data_version':f"egooops-40videos-{len(records)}segments-v2-20261127",
              'license':'CC-BY-SA-4.0 dataset/derived artifacts; torchvision BSD-3-Clause code and ImageNet pretrained-weight terms apply.',
              'checkpoint':checkpoint.name,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'frames':16,'min_duration_seconds':.25,'max_duration_seconds':30.,'approval_eligible':False,
              'limitations':['이전부터 확인한 시험49구간을 재사용한 비교이며 새 독립 평가가 아닙니다.',
                '레고·종이접기 제품 검사 모델이 아니며 참가자 분리를 확인하지 못했습니다.',
                '긴 추가 학습 구간은 전체 주석으로 학습했습니다. 서비스 입력은0.25~30초로 제한되며 길이 분포 차이가 있습니다.',
                '정상 후보는 완성품 정상·단계 순서·조립 승인이 아닙니다. 오류 위치와 수정 방법은 예측하지 않습니다.',
                f"재사용시험 오류 재현율 {test_metrics['raw_error_recall']:.3f}, 정상 오경보율 {test_metrics['normal_false_alarm_rate']:.3f}, 판단 비율 {test_metrics['coverage']:.3f}."]}
    if normal_t>1 and error_t>1:manifest['limitations'].append('검증 기준 미충족으로 모든 요청에서 실제 점수만 제공하고 판단은 보류합니다.')
    if test_metrics['macro_f1']<old_metrics['macro_f1'] or test_metrics['normal_false_alarm_rate']>old_metrics['normal_false_alarm_rate']:
        manifest['title']='영상 재학습 비교 · 판정 보류 — EgoOops v2'
        manifest['release_policy']='scores_only_failed_comparison'
        manifest['release_policy_evidence']={'old_macro_f1':old_metrics['macro_f1'],'new_macro_f1':test_metrics['macro_f1'],
            'old_normal_false_alarm_rate':old_metrics['normal_false_alarm_rate'],'new_normal_false_alarm_rate':test_metrics['normal_false_alarm_rate'],
            'benchmark_normal_candidate_false_accept_rate':test_metrics['normal_candidate_false_accept_rate'],
            'checkpoint_thresholds_unchanged':True,'evaluation_predictions_unchanged':True,'serving_decision':'uncertain_for_all_requests'}
        manifest['limitations'].append('검증 자료로 선택한 후보지만 재사용 시험에서 기존보다 악화해 실제 점수만 제공하고 모든 요청의 판단을 보류합니다. 기존 모델을 대체하지 않습니다. 평가 기록과 체크포인트 임계값은 변경하지 않았습니다.')
    for name,obj in [('metrics.json',report),('manifest.json',manifest),('test-predictions.json',new_test),('validation-predictions.json',
            [{**records[i],'scores':probs[i].tolist(),'decision':d} for i,d in zip(val,val_decisions)])]:
        (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'selected':summary['id'],'old_test':old_metrics,'new_test':test_metrics,
                      'parameters':[old_parameter_count,summary['supervised_parameters']],'thresholds':[normal_t,error_t]},indent=2),flush=True)

if __name__=='__main__':main()
