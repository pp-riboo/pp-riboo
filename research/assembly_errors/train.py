"""Train a participant-disjoint, state-conditioned real assembly-error baseline.
Frozen MobileNetV3 + trainable classifier. Error labels come from human annotations.
"""
from pathlib import Path
from collections import Counter
import copy
import hashlib
import json
import random
import time
import math
import torch
from torch import nn
from PIL import Image
from torchvision import models
from model import encoder,head,preprocess,CLASSES

ROOT=Path(__file__).resolve().parent
SEED=20261127

def metrics(truth,probabilities,normal_threshold=.5,error_threshold=.5):
    y=truth.tolist();probs=probabilities.tolist();pred=[max(range(len(CLASSES)),key=lambda k:p[k]) for p in probs]
    confusion=[[0]*len(CLASSES) for _ in CLASSES]
    for target,guess in zip(y,pred):
        if target>=0:confusion[target][guess]+=1
    f1s=[];recalls=[];classes={}
    for k,name in enumerate(CLASSES):
        tp=confusion[k][k];actual=sum(confusion[k]);predicted=sum(row[k] for row in confusion)
        precision=tp/predicted if predicted else 0.;recall=tp/actual if actual else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        classes[name]={'support':actual,'precision':precision,'recall':recall,'f1':f1};f1s.append(f1);recalls.append(recall)
    decisions=['normal_candidate' if guess==0 and p[0]>=normal_threshold else
               'suspected_error' if guess>0 and p[guess]>=error_threshold else 'uncertain' for guess,p in zip(pred,probs)]
    errors=[i for i,t in enumerate(y) if t!=0];normals=[i for i,t in enumerate(y) if t==0]
    false_accept=sum(decisions[i]=='normal_candidate' for i in errors)
    known=[i for i,t in enumerate(y) if t>=0]
    accepted=[i for i,d in enumerate(decisions) if d!='uncertain']
    n=len(errors);phat=false_accept/n if n else 0.;z=1.95996398454
    denominator=1+z*z/n if n else 1
    center=(phat+z*z/(2*n))/denominator if n else 0.
    half=z*math.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/denominator if n else 0.
    return {'samples':len(y),'known_class_samples':len(known),'unseen_error_samples':len(y)-len(known),
            'accuracy':sum(pred[i]==y[i] for i in known)/len(known) if known else None,
            'balanced_accuracy':sum(recalls)/len(CLASSES),'macro_f1':sum(f1s)/len(CLASSES),'per_class':classes,
            'confusion_matrix_rows_truth_columns_pred':confusion,'normal_candidate_false_accept_count':false_accept,
            'error_sample_count':len(errors),'normal_candidate_false_accept_rate':false_accept/len(errors) if errors else None,
            'false_accept_wilson_95_interval':[max(0.,center-half),min(1.,center+half)] if n else None,
            'normal_candidate_recall':sum(decisions[i]=='normal_candidate' for i in normals)/len(normals) if normals else None,
            'coverage':len(accepted)/len(y) if y else 0.,'decision_counts':dict(Counter(decisions)),
            'raw_error_detection_recall':sum(pred[i]!=0 for i in errors)/len(errors) if errors else None},decisions

def tune_thresholds(y,prob):
    # Calibrate only using validation data. No test/OOD labels are consulted.
    pred=prob.argmax(1);confidence=prob.max(1).values
    candidates=[i/100 for i in range(50,100)]+[.995,1.000001]
    best_normal=(0,1.000001)
    for threshold in candidates:
        accepted=(pred==0)&(confidence>=threshold)
        false_accept=float((accepted&(y!=0)).sum())/max(1,int((y!=0).sum()))
        correct=int((accepted&(y==0)).sum())
        if false_accept<=.05 and correct>=3 and correct>best_normal[0]:best_normal=(correct,threshold)
    best_error=(0,1.000001)
    for threshold in candidates:
        accepted=(pred>0)&(confidence>=threshold)
        count=int(accepted.sum())
        precision=float((accepted&(y!=0)).sum())/max(1,count)
        if precision>=.8 and count>=3 and count>best_error[0]:best_error=(count,threshold)
    return best_normal[1],best_error[1]

def main():
    torch.set_num_threads(4);torch.manual_seed(SEED);random.seed(SEED)
    records=json.loads((ROOT/'prepared/records.json').read_text())
    report=json.loads((ROOT/'prepared/report.json').read_text())
    out=ROOT/'results';out.mkdir(exist_ok=True)
    started=time.monotonic()
    network=models.mobilenet_v3_small(weights=None)
    weights=ROOT.parent/'torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth'
    network.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    network.classifier=nn.Identity();network.eval()
    for p in network.parameters():p.requires_grad=False
    transformation=preprocess();features=[]
    with torch.inference_mode():
        for first in range(0,len(records),32):
            batch=[]
            for r in records[first:first+32]:
                with Image.open(ROOT/r['path']) as image:batch.append(transformation(image))
            features.append(network(torch.stack(batch)))
            if first%320==0:print('features',first,len(records),flush=True)
    features=torch.cat(features).clone()
    truth=torch.tensor([r['label'] for r in records],dtype=torch.long)
    states=torch.nn.functional.one_hot(torch.tensor([r['expected_state_id']-1 for r in records]),22).float()
    indexes={s:torch.tensor([i for i,r in enumerate(records) if r['split']==s and r['label']>=0]) for s in ['train','val','test']}
    ood=torch.tensor([i for i,r in enumerate(records) if r['label']<0],dtype=torch.long)
    mean=features[indexes['train']].mean(0,keepdim=True)
    std=features[indexes['train']].std(0,keepdim=True).clamp_min(.05)
    values=torch.cat([(features-mean)/std,states],dim=1)
    classifier=head();optimizer=torch.optim.AdamW(classifier.parameters(),lr=.001,weight_decay=.04)
    class_counts=torch.bincount(truth[indexes['train']],minlength=len(CLASSES)).float()
    class_weights=(class_counts.sum()/(len(CLASSES)*class_counts)).sqrt()
    loss_fn=nn.CrossEntropyLoss(weight=class_weights)
    best_score=-1.;best_state=None;history=[]
    for epoch in range(1,161):
        classifier.train();order=indexes['train'][torch.randperm(len(indexes['train']))]
        for batch in order.split(32):
            optimizer.zero_grad();loss=loss_fn(classifier(values[batch]),truth[batch]);loss.backward();optimizer.step()
        classifier.eval()
        with torch.inference_mode():
            val_logits=classifier(values[indexes['val']]);val_prob=val_logits.softmax(1)
            score,_=metrics(truth[indexes['val']],val_prob)
            ce=nn.functional.cross_entropy(val_logits,truth[indexes['val']]).item()
        row={'epoch':epoch,'val_macro_f1':score['macro_f1'],'val_cross_entropy':ce};history.append(row)
        selection=score['macro_f1']-.001*ce
        if selection>best_score:best_score=selection;best_state=copy.deepcopy(classifier.state_dict());best_epoch=epoch
        if epoch==1 or epoch%40==0:print(row,flush=True)
    classifier.load_state_dict(best_state);classifier.eval()
    with torch.inference_mode():logits=classifier(values)
    temperatures=[.5,.75,1.,1.5,2.,3.,4.]
    temperature=min(temperatures,key=lambda t:nn.functional.cross_entropy(logits[indexes['val']]/t,truth[indexes['val']]).item())
    probabilities=(logits/temperature).softmax(1)
    normal_threshold,error_threshold=tune_thresholds(truth[indexes['val']],probabilities[indexes['val']])
    results={s:metrics(truth[idx],probabilities[idx],normal_threshold,error_threshold)[0] for s,idx in indexes.items()}
    if len(ood):results['unseen_placement_errors']=metrics(truth[ood],probabilities[ood],normal_threshold,error_threshold)[0]
    results['test_by_error_subtype']={}
    for category in sorted({r['source_error_category'] for r in records if r['split']=='test' and r['label']==1}):
        idx=torch.tensor([i for i,r in enumerate(records) if r['split']=='test' and r['source_error_category']==category])
        subgroup=metrics(truth[idx],probabilities[idx],normal_threshold,error_threshold)[0]
        results['test_by_error_subtype'][str(category)]={key:subgroup[key] for key in [
            'samples','raw_error_detection_recall','normal_candidate_false_accept_count',
            'normal_candidate_false_accept_rate','false_accept_wilson_95_interval','coverage','decision_counts']}
    results['test_by_expected_state']={}
    for state in report['supported_state_ids']:
        idx=torch.tensor([i for i,r in enumerate(records) if r['split']=='test' and r['expected_state_id']==state])
        results['test_by_expected_state'][str(state)]=metrics(truth[idx],probabilities[idx],normal_threshold,error_threshold)[0]
    # A state-only baseline quantifies the shortcut possible from expected-state frequencies.
    state_priors={state:(torch.bincount(truth[indexes['train']][torch.tensor([records[i]['expected_state_id']==state for i in indexes['train'].tolist()])],minlength=len(CLASSES)).float()+1) for state in report['supported_state_ids']}
    state_only=torch.stack([state_priors[r['expected_state_id']]/state_priors[r['expected_state_id']].sum() for r in records])
    results['state_only_test_baseline']=metrics(truth[indexes['test']],state_only[indexes['test']])[0]
    output={'task':'state_conditioned_real_assembly_error_classification','source_domain':'industreal_stemfie_car',
            'seed':SEED,'epochs':160,'selected_epoch':best_epoch,'temperature':temperature,
            'normal_threshold':normal_threshold,'error_threshold':error_threshold,
            'metrics':results,'dataset_report':report,'elapsed_seconds':time.monotonic()-started,
            'versions':{'torch':str(torch.__version__)},
            'approval_eligible':False,'localization_trained':False}
    (out/'metrics.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    _,decisions=metrics(truth,probabilities,normal_threshold,error_threshold)
    predictions=[{**r,'scores':probabilities[i].tolist(),'predicted_label_index':int(probabilities[i].argmax()),'decision':decisions[i]} for i,r in enumerate(records)]
    (out/'predictions.json').write_text(json.dumps(predictions,indent=2),encoding='utf-8')
    checkpoint=out/'assembly-error-mobilenetv3.pt'
    torch.save({'encoder':network.state_dict(),'head':best_state,'feature_mean':mean,'feature_std':std,
                'temperature':temperature,'normal_threshold':normal_threshold,'error_threshold':error_threshold,
                'classes':CLASSES,'preprocessing':'RGB ImageOps.pad 224x224 black, tensor, ImageNet normalize',
                'release_status':'research_only_not_for_approval'},checkpoint)
    limitations=['IndustReal의 3D 프린트 STEMFIE 자동차 자료로 학습했습니다. 레고·종이접기 검사 모델이 아닙니다.',
        '기대 조립 상태를 입력해야 합니다. 사진만으로 절차상 누락을 판단하지 않습니다.',
        '촬영 참가자를 분리한 일부 표본의 연구 결과이며 공식 전체 벤치마크 결과가 아닙니다.',
        '정상·오류 이진 분류만 지원합니다. 오류 종류와 위치, 수정 동작은 예측하지 않습니다.',
        '모든 분할에 정상·오류 비교 자료가 있는 상태 8·18만 지원합니다.',
        '검증 macro-F1은 0.376으로 일반화가 불안정합니다. 시험 79장 중 57장은 판단을 보류했습니다.',
        '검증·시험 표본이 적고 실사용 품질을 입증하지 못했습니다. 앱 진행을 자동 승인하지 않습니다.']
    manifest={'id':'industreal-errors-v1','title':'실제 조립 오류 연구 모델 — IndustReal',
        'domain':'industreal_stemfie_car','model_version':'mnv3-state-errors-20261127-v1',
        'data_version':'industreal-extension-v2-range-sample-20261127',
        'license':'Dataset Apache-2.0; torchvision code BSD-3-Clause; ImageNet pretraining terms apply.',
        'checkpoint':checkpoint.name,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'classes':CLASSES,'expected_state_ids':[str(s) for s in report['supported_state_ids']],
        'architecture':'MobileNetV3-Small frozen 576 + 22-state one-hot -> Linear128/ReLU/Dropout0.2/Linear2',
        'preprocessing':{'image_size':[224,224],'resize':'aspect_ratio_preserving_black_letterbox',
                         'mean':[.485,.456,.406],'std':[.229,.224,.225]},
        'approval_eligible':False,'limitations':limitations}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='dataset_report'},indent=2),flush=True)

if __name__=='__main__':main()
