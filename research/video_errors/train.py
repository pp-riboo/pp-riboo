"""Train a real segment-error GRU model with video-disjoint held-out evaluation."""
from pathlib import Path
from collections import Counter
import copy,hashlib,json,random,time
import torch
from torch import nn
from predict import encoder,TemporalHead
from metrics import evaluate,thresholds

ROOT=Path(__file__).resolve().parent
SEED=20261127

def main():
    started=time.monotonic();torch.set_num_threads(2);torch.manual_seed(SEED);random.seed(SEED)
    records=json.loads((ROOT/'frame-records.json').read_text(encoding='utf-8'))
    split=json.loads((ROOT/'split.json').read_text());contexts=split['context_ids']
    cached=torch.load(ROOT/'features.pt',map_location='cpu',weights_only=True)
    assert cached['record_ids']==[r['id'] for r in records]
    features=cached['features'];truth=torch.tensor([r['label'] for r in records])
    indexes={s:torch.tensor([i for i,r in enumerate(records) if r['split']==s]) for s in ['train','val','test']}
    assert set(contexts)=={records[i]['context_id'] for i in indexes['train'].tolist()}, 'A context lost all training coverage after media filtering'
    mean=features[indexes['train']].mean((0,1),keepdim=False)
    std=features[indexes['train']].std((0,1),keepdim=False).clamp_min(.05)
    values=(features-mean)/std
    context=nn.functional.one_hot(torch.tensor([contexts.index(r['context_id']) for r in records]),len(contexts)).float()
    head=TemporalHead(len(contexts));optimizer=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.05)
    counts=torch.bincount(truth[indexes['train']],minlength=2).float()
    loss_fn=nn.CrossEntropyLoss(weight=counts.sum()/(2*counts))
    history=[];best=-1.;best_state=None
    for epoch in range(1,181):
        head.train();order=indexes['train'][torch.randperm(len(indexes['train']))]
        for batch in order.split(24):
            optimizer.zero_grad();logits=head(values[batch],context[batch])
            loss=loss_fn(logits,truth[batch]);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),2.);optimizer.step()
        head.eval()
        with torch.inference_mode():logits=head(values[indexes['val']],context[indexes['val']])
        report,_=evaluate(truth[indexes['val']],logits.softmax(1))
        ce=nn.functional.cross_entropy(logits,truth[indexes['val']]).item()
        score=report['macro_f1']-.001*ce
        history.append({'epoch':epoch,'val_macro_f1':report['macro_f1'],'val_cross_entropy':ce})
        if score>best:best=score;best_state=copy.deepcopy(head.state_dict());best_epoch=epoch
        if epoch==1 or epoch%30==0:print(history[-1],flush=True)
    head.load_state_dict(best_state);head.eval()
    with torch.inference_mode():logits=head(values,context)
    temperature=min([.5,.75,1.,1.5,2.,3.,4.],key=lambda t:nn.functional.cross_entropy(logits[indexes['val']]/t,truth[indexes['val']]).item())
    probabilities=(logits/temperature).softmax(1)
    normal_threshold,error_threshold=thresholds(truth[indexes['val']],probabilities[indexes['val']])
    metrics={s:evaluate(truth[ix],probabilities[ix],normal_threshold,error_threshold)[0] for s,ix in indexes.items()}
    global_prior=(torch.bincount(truth[indexes['train']],minlength=2).float()+1)
    global_prior/=global_prior.sum()
    priors={}
    for name in contexts:
        ids=[i for i in indexes['train'].tolist() if records[i]['context_id']==name]
        p=torch.bincount(truth[ids],minlength=2).float()+1;priors[name]=p/p.sum()
    context_probs=torch.stack([priors[r['context_id']] for r in records])
    metrics['majority_test_baseline']=evaluate(truth[indexes['test']],global_prior.expand(len(indexes['test']),-1))[0]
    metrics['context_only_test_baseline']=evaluate(truth[indexes['test']],context_probs[indexes['test']])[0]
    metrics['test_by_task']={}
    for task in sorted({r['task_id'] for r in records}):
        ids=torch.tensor([i for i in indexes['test'].tolist() if records[i]['task_id']==task])
        result=evaluate(truth[ids],probabilities[ids],normal_threshold,error_threshold)[0]
        if len(set(truth[ids].tolist()))<2:result['balanced_accuracy']=None;result['macro_f1']=None
        metrics['test_by_task'][task]=result
    output=ROOT/'results';output.mkdir(exist_ok=True)
    network=encoder();weights=torch.load(ROOT.parent/'torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth',map_location='cpu',weights_only=True)
    network.load_state_dict({k:v for k,v in weights.items() if not k.startswith('classifier.')})
    checkpoint=output/'egooops-video-gru.pt'
    torch.save({'encoder':network.state_dict(),'head':best_state,'feature_mean':mean,'feature_std':std,
                'context_ids':contexts,'classes':['normal','mistake'],'temperature':temperature,
                'normal_threshold':normal_threshold,'error_threshold':error_threshold,
                'architecture':'MobileNetV3Small 576 -> GRU64 -> temporal mean + context onehot -> Linear64/ReLU/Dropout.3/Linear2',
                'frames':16,'seed':SEED,'selected_epoch':best_epoch,
                'preprocessing':{'rgb':True,'resize':'aspect-preserving pad224 black','mean':[.485,.456,.406],'std':[.229,.224,.225]},
                'approval_eligible':False},checkpoint)
    _,decisions=evaluate(truth,probabilities,normal_threshold,error_threshold)
    predictions=[{**r,'scores':probabilities[i].tolist(),'predicted_label_index':int(probabilities[i].argmax()),'decision':decisions[i]} for i,r in enumerate(records)]
    results={'seed':SEED,'epochs':180,'selected_epoch':best_epoch,'temperature':temperature,
             'normal_threshold':normal_threshold,'error_threshold':error_threshold,'metrics':metrics,
             'grouping':split['grouping'],'participant_disjoint_verified':False,'split':split,
             'elapsed_training_seconds':time.monotonic()-started,'torch':str(torch.__version__),
             'test_used_for_model_selection':False,'approval_eligible':False,
             'effective_split_class_counts':{s:dict(Counter(records[i]['label'] for i in ix.tolist())) for s,ix in indexes.items()},
             'media_exclusions':json.loads((ROOT/'media-excluded.json').read_text())}
    manifest={'id':'egooops-video-v1','title':'실제 작업 영상 실수 연구 모델 — EgoOops',
              'domain':'egooops_procedural_clips','input_type':'video','task_kind':'clip_error_classification',
              'context_ids':contexts,'model_version':'mobilenetv3-gru-20261127-v1','data_version':f'egooops-40videos-{len(records)}segments-20261127',
              'license':'CC-BY-SA-4.0 (EgoOops dataset and derived research artifact); torchvision BSD-3-Clause code; ImageNet pretrained weights terms apply',
              'checkpoint':checkpoint.name,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'frames':16,'min_duration_seconds':.25,'max_duration_seconds':30.,'approval_eligible':False,
              'limitations':['레고·종이접기 제품 검사 모델이 아닙니다. 장난감 블록과 실험·회로의 짧은 작업 구간만 학습했습니다.',
                '공개 주석으로 원본 영상은 분리했지만 참가자 식별 정보가 없어 참가자 분리는 검증하지 못했습니다.',
                '정상은 해당 구간에 실행 실수 라벨이 없다는 뜻이며 완성품 정상·순서 준수·조립 승인을 의미하지 않습니다.',
                '수정·기타 오류·절차 미정·30초 초과 구간을 학습에서 제외했습니다. 오류 위치와 수정 방법은 예측하지 않습니다.',
                '실제 서비스 분포와 다르고 시험 실수는 5구간뿐이므로 일반화와 오승인율을 입증하지 못했습니다.',
                f"검증 F1 {metrics['val']['macro_f1']:.3f}, 시험 F1 {metrics['test']['macro_f1']:.3f}; 시험 판단 보류 {metrics['test']['decision_counts'].get('uncertain',0)}/{metrics['test']['samples']}구간."]}
    if normal_threshold>1 and error_threshold>1:
        manifest['limitations'].append('검증 성능 기준을 충족하지 못해 이 버전은 실제 점수만 제공하고 모든 요청의 판단을 보류합니다. 오류 위치·수정 안내·조립 승인에 사용할 수 없습니다.')
    for name,obj in [('metrics.json',results),('history.json',history),('predictions.json',predictions),('manifest.json',manifest)]:
        (output/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'selected_epoch':best_epoch,'temperature':temperature,'thresholds':[normal_threshold,error_threshold],
                      'val':metrics['val'],'test':metrics['test'],'baseline':metrics['context_only_test_baseline']},indent=2),flush=True)

if __name__=='__main__':main()
