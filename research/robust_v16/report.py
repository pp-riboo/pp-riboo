import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from crossfit import *

def main():
    out=ROOT/'results';a=read(R/'recall_v8/results/lego/comparison.json');v8=a['arms']['v8_retrained_development_threshold']['full_raw'];cats=['Bird','Elephant','Parrot','Pig','Scorpion','Unicorn'];v8['by_category']={cat:aggregate([r for r in a['rows']['v8_retrained_development_threshold'] if r['category']==cat]) for cat in cats};v14=read(R/'reference_v14/results/aligned/matched-metrics.json')['roi_support-ensemble'];v15=read(R/'calibration_v15/results/expanded/metrics.json')['ensemble'];arms={arm:read(out/arm/'metrics.json')['ensemble'] for arm in ['context','color_roi','multiscale']};m=arms['multiscale'];seg=read(out/'seg-metrics.json');verify=read(out/'verification.json');audit=read(out/'v15-diagnosis.json')['by_category'];variance=read(out/'multiscale/variance.json');versions={'v8':v8,'v14':v14,'v15':v15,'v16 context 대조':arms['context'],'v16 color_roi 대조':arms['color_roi'],'v16 multiscale 주 후보':m};dump(out/'comparison.json',versions)
    follow=read(out/'fivework/metrics.json')['ensemble'];versions['v16 다섯 작품 학습 후속']=follow;dump(out/'comparison.json',versions)
    target=all(m['by_category'][cat]['hits']>v15['by_category'][cat]['hits'] for cat in ['Bird','Scorpion','Unicorn']) and m['by_category']['Pig']['hits']>=13 and m['by_category']['Elephant']['hits']>=11 and m['false_alarms']<=2
    verdict='재사용 시험에서 지정한 동시 유지 조건을 충족했습니다. 독립 평가로 확인된 일반화 성능은 아닙니다.' if target else '세 작품 검출 증가·Pig/Elephant 검출 유지·오경보2건 이하를 동시에 만족하지 못했습니다.'
    table='\n'.join(f"| {name} | {x['hits']}/124 | {x['false_alarms']}/30 | {x['macro_f1']:.4f} | {x['category_mean_auc']:.4f} |" for name,x in versions.items());per='\n'.join('| '+cat+' | '+' | '.join(f"{x['by_category'][cat]['hits']}/{x['by_category'][cat]['missing']} · {x['by_category'][cat]['false_alarms']}/5" for x in [v8,v14,v15,m])+' |' for cat in cats)
    region=read(out/'region-audit.json')['by_category'];previous=read(R/'calibration_v15/results/region-audit.json')['by_category'];regtable='\n'.join(f"| {cat} | {previous[cat]['aligned_union_error_coverage']:.1%} → {region[cat]['aligned_union_error_coverage']:.1%} | {previous[cat]['missing_new_alignment_success']} → {region[cat]['missing_new_alignment_success']} |" for cat in cats)
    text=f'''# v16: Bird·Scorpion·Unicorn 검출 저하 분석과 GPU 재학습

2026-11-29 정리. **{verdict}** 기존 v8 연구 기준 모델을 유지하고 자동 승인·서버·Unity 연결은 변경하지 않았습니다. 작품마다 유리한 모델을 골라 합친 결과는 만들지 않았습니다.

## 비교 결과

같은 공개 MAD-Real 누락124장·정상30장 전체의 원점수 비교입니다. 정렬 실패도 포함해 이전 결과와 같은 사진을 비교했습니다. 실제 추론에서 정렬 실패는 판정null·재촬영이며 정상으로 간주하지 않습니다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품별 평균 AUC |
|---|---:|---:|---:|---:|
{table}

각 셀은 `누락 검출 · 정상 오경보`입니다. 각 작품의 정상 사진은5장뿐입니다.

| 작품 | v8 | v14 | v15 | v16 주 후보 |
|---|---:|---:|---:|---:|
{per}

v16 주 후보의 정렬 성공 부분은 검출{m['accepted_registration']['hits']}/{m['accepted_registration']['missing']}건·오경보{m['accepted_registration']['false_alarms']}/{m['accepted_registration']['normal']}건입니다. 정렬 성공 집합은 버전별로 달라 부분집합 수치만으로 개선을 주장하지 않습니다. 전체 실패 설정과 대조 실험도 `results/comparison.json`에 남겼습니다.

**채택하지 않은 이유:** 주 후보는 Pig13→17건, Scorpion9→10건, Unicorn3→5건으로 검출이 늘었지만 Bird8→7건, Elephant11→9건으로 줄었고 전체 오경보2→9건으로 증가했습니다. 대조 `context`도66건 검출·오경보5건으로 유지 조건을 넘었습니다. 부품 분리의 합성 시험 성능 향상을 실제 오류 판정 개선으로 바꾸어 보고하지 않았습니다.

주 후보를 본 뒤 평가 작품만 제외하고 나머지5작품을 전부 학습하는 후속도 실행했습니다. 내부 검증은4작품 학습/1작품 평가로 바꾸고108개 판정층을 추가 GPU 학습했습니다. 결과는{follow['hits']}/124건·오경보{follow['false_alarms']}/30건이며 Bird8건·Scorpion10건·Unicorn8건·Pig13건·Elephant6건으로 동시 유지에 실패했습니다. 기존4작품 학습과 데이터 예산이 다르고, 사전에 지정한 주 후보도 아닙니다. `fivework-protocol.json`과 `results/fivework`에 별도로 보존했습니다.

## 이번 변경에서 확인한 추가 한계

Bird는 주 후보에서 AUC0.8818→0.9818로 순위가 개선됐지만 검출은8→7건이었습니다. 해당 작품에서 정상과 누락을 구분하는 점수 순위와, 다른 작품에서 가져온 운영 경계의 문제를 구분해야 합니다. 내부 학습 작품 수를 늘려도 Bird 검출은8건에 그쳤습니다. 시험 정답으로 Bird 전용 경계를 낮추면 이 문제를 숨길 수 있어 그렇게 하지 않았습니다.

같은 새 분리 모델에서 기존 영역 특징만 쓴 `color_roi`는53건·오경보4건이고, 전체/작은 영역 특징을 추가한 주 후보는65건·오경보9건입니다. 작은 누락뿐 아니라 정상의 국소 차이에도 더 민감해진 결과입니다. 다만 모델 선택과 특징 수가 함께 달라졌으므로 추가 오경보 전부를 작은 영역 특징 하나의 독립 효과로 단정하지 않았습니다. 색 증강으로도 실제3D시점 차이·가림·모든 부품 대응을 해결하지 못했습니다.

## v15의 감소 원인 분석

v14가 잡았지만 v15가 놓친 사진은 Bird8장, Scorpion4장, Unicorn5장입니다. Bird는 새로 잡은1장도 있어 순감소7장입니다. 이 중 정상 참조 사진이 바뀐 것은 Bird1장·Scorpion1장·Unicorn0장이었습니다. 따라서 참조 사진 변경만으로 검출 저하를 설명할 수 없습니다.

정상 참조가 같아도 전경 특징점이 달라 정렬 행렬은 변했습니다. 384픽셀 영상의 모서리와 중심점에서 측정한 평균 변위는 새 미검출 중 같은 참조 사례에서 Bird5.78px, Scorpion2.82px, Unicorn2.71px입니다. 작은 뿔·돌출부·꼬리 끝에는 무시하기 어려운 차이입니다. 이 관찰만으로 변위가 모든 미검출의 원인임을 증명하지는 않습니다.

새 미검출 사진의 평균 오류 영역 포함률은 Bird95.0→96.8%, Scorpion88.9→90.1%, Unicorn89.7→93.6%였습니다. **영역이 오류 위치를 더 포함해도 사진 전체 판정이 낮아질 수 있었습니다.** 작은 누락 신호가 집계·정상 보정·판정층에서 충분히 반영되지 않는 가설을 검사했습니다. 손실된 검출 중 시험 정상 점수보다 높으면서 경계만 넘지 못한 사진은 세 작품 각각1장뿐이었습니다. 나머지는 정상 점수 범위와 겹쳐 임계값을 낮추기만 하면 오경보 위험이 있습니다. 시험 정상 최대점수는 사후 분석에만 썼고 학습·경계 선택에는 쓰지 않았습니다.

`previews/*-lost.png`는 검사 사진·v14참조·v15참조·정답 위치를 나란히 보여주는 진단 그림입니다. Bird의 작은 돌출부, Scorpion 꼬리 끝, Unicorn의 뿔/꼬리처럼 국소 변화가 포함됩니다. 정답 위치는 진단용이며 추론 입력이 아닙니다. 실제3D가림 판정 정답은 없어 가림 원인을 확정하지 않았습니다.

## 공개 자료와 실제 학습

[Houdini Lego SDG](https://huggingface.co/datasets/nathankimnguyen412/houdini-lego-sdg)의 기존 v2/v3 공개 사진4,000장과 COCO영역 정답을 재사용했습니다. **이번 회차 새 다운로드는0장**입니다. 기존 분할인 학습3,200장·개발400장·시험400장을 유지했습니다. 자료 카드의CC BY4.0와 [MAD/PAD 공식 자료](https://github.com/EricLee0224/PAD)의CC BY-NC-SA4.0 출처를 확인했고 `ATTRIBUTION.md`에 구분했습니다. SDG는 부품 영역 학습 자료이며 누락 오류 정답이 아닙니다. 실제 누락 판정층은 기존 MAD-Real 정답으로 학습했습니다.

1. **색·밝기 변화 학습:** v15 분리 모델에서 시작해 인코더와 디코더 총{seg['parameters']:,}파라미터를 로컬 GPU에서12epoch 미세조정했습니다. 학습 배치의 약 절반에서 부품 영역을 어두운 색·중립색·무작위 색으로 바꾸되 음영을 남기고 배경 밝기도 변화시켰습니다. 합성 오류 장면이나 새 누락 정답을 만든 것이 아닙니다.
2. **작은 변화 특징:** v15의 부품 영역109특징 외에 전체 사진54특징, 채널별 최대값·상위8픽셀 평균·2×2/4×4지역 평균 최대값36특징을 추가했습니다. 작은 누락이 넓은 영역 평균에 묻히는 문제를 줄이려는 시도입니다. 신규 누락 판정층은200파라미터입니다. 잔차 특징을 추출하는 별도 ResNet18은 고정이고, 부품 분리 인코더는 실제 변경됐습니다.
3. **어려운 작품 손실 반영:** 기존 작품/정상·오류 균형 손실에 작품별 손실의 부드러운 최대값을 섞었습니다. 높은 손실을 가진 학습 작품의 영향을 늘리되, 평가 작품 이름별 규칙은 만들지 않았습니다. 목적식은 볼록 선형 분류 학습이며 GPU float64와L2규제를 사용했습니다.
4. **대조와 선택:** `context`는 v15 영역/정렬에 전체 사진 특징을 추가한 대조입니다. `color_roi`는 새 색 증강 분리와 기존109특징, `multiscale`은 새 분리와 전체/작은 영역199특징의 주 후보입니다. 세 설정 모두 새 손실을 사용하므로 각 요인의 독립 효과를 완전히 분리한 실험은 아닙니다. 실험 조건은 `protocol.json`에 학습 전에 고정했습니다.

평가 작품과 다음 예약 작품을 제외한4작품만 경사 학습에 쓰고, 그 안에서 다시1작품씩 제외한 내부 예측으로 규제강도와 경계를 고릅니다. 정상 지원10장은 추론 조건으로 제공됩니다. 선택 기준은 v15와 같은 내부 정상 오경보20%이하·작품별40%이하에서 평균 작품F1 최대화입니다. 이 제약이 실제 새 작품의 오경보율을 보장하지는 않습니다. 시험 정답으로 경계를 조정하지 않았습니다.

분리 시험IoU는 원본 합성 사진 {seg['before_test_iou']['clean']:.4f}→{seg['after_test_iou']['clean']:.4f}, 정해진 색변형 시험 {seg['before_test_iou']['stress']:.4f}→{seg['after_test_iou']['stress']:.4f}입니다. 개발 원본/색변형 평균IoU로{seg['selected_epoch']}epoch를 선택했습니다. 인코더 최대 가중치 변화{seg['max_encoder_delta']:.6f}, 분리 학습 스크립트 시간{seg['seconds']:.2f}초입니다. **합성 분리·색변형 성능이며 실제 누락 판정률이 아닙니다.** 색변형은 같은 원본의 파생 자료라 독립 사진 수를 늘려 세지 않았습니다.

판정층 초기값3개 사이 주 후보의 판정 불일치는{variance['disagreement_images']}장, 점수 표준편차 평균{variance['mean_score_std']:.3g}입니다. 분리 신경망 자체는 초기값1개만 학습했습니다.

## 영역·정렬 진단

| 작품 | 오류 마스크 포함률 v15→v16 | 누락 사진 정렬 성공 수 v15→v16 |
|---|---:|---:|
{regtable}

위 포함률은 사후 진단입니다. 새 위치 추론IoU나 부품ID 정확도가 아니며 CLI는 `research_locations=[]`입니다. 같은 사진에서 검증된 수정 위치·조립 방법을 완성했다는 뜻이 아닙니다.

## 실행 방법과 검증

프로젝트 루트에서 기존 GPU환경으로 실행합니다. 첫 정상 참조는 전역 참조이며 추가 참조는 해당 작품/단계의 후보 목록입니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/robust_v16/predict.py photo.jpg --reference normal.jpg --reference normal2.jpg --work Bird
.\\.venv-gpu\\Scripts\\python.exe research/robust_v16/predict.py photo.jpg --reference normal.jpg --work Bird --arm context
.\\.venv-gpu\\Scripts\\python.exe research/robust_v16/verify.py
```

`--arm color_roi`로 다른 대조도 실행할 수 있습니다. 저장된 정상 지원 통계는 공개6작품용이며 임의의 새 작품에 그대로 적용할 수 없습니다. 출력은 실제 모델 추론이며 `status=uncertain`, `can_advance=false`를 유지합니다. 정렬 실패는 판정null·재촬영입니다.

탐색 후속은 `--arm fivework`입니다. `fivework.py`로 재학습하며 기존 주 후보와 별도 체크포인트를 사용합니다.

재현 순서는 `audit.py`→`train_seg.py`→`prepare.py`→`prepare_aligned.py`→`train.py --arm context/color_roi/multiscale`(각각 실행)→`region_audit.py`→`verify.py`입니다. 완료된 학습은 덮어쓰기를 거부합니다. 이전 공개 다운로드·v12특징 캐시·v15분리 캐시가 필요합니다. 공유ZIP은 추론용 코드/가중치/결과/출처만 포함합니다.

검증에서 신규 학습 모델{verify['trained_models']}개, 평가 점수{verify['held_scores']}개, 내부 검증 점수{verify['oof_scores']}개, 실제 사진 추론{verify['photo_cli']}건과 분리 시험IoU를 재계산했습니다. 학습 제외 작품과 모델/임계값 선택을 확인했고 v8·v14·v15 공유ZIP 해시는 그대로입니다.

## 개인정보와 남은 작업

개인 사진·사용자 계정/이메일·외부 추적·외부 학습 업로드를 사용하지 않았습니다. 알려진 로컬 사용자명·프로필·컴퓨터명 검사에서 일치0건입니다. 모든 개인정보 유형에 대한 완전 탐지를 보장하는 검사는 아닙니다. 공개 저작자 출처는 유지합니다. 원본 사진·캐시·진단 이미지·로그·가상환경은 공유ZIP에서 제외합니다. 프로젝트 밖의 관련 없는 파일을 수정하지 않았습니다.

같은154장 시험을 여러 버전에서 반복 사용한 연구 비교이며 이번 설계도 과거 결과의 영향을 받았습니다. v8은 과거 정상 학습 조건이 달라 완전히 같은 학습 조건 비교가 아닙니다. 정상 각5장으로 낮은 오경보율의 일반화를 입증할 수 없습니다. 독립 공개 실사진 시험과 같은 시점 정상→실제 부품 제거→복구 자료가 다음 검증에 필요합니다. 새 작품의 정상 지원과 가시성/가림 정답도 필요합니다. 촬영 형식은 기존 `docs/target-error-capture.md`, `docs/capture-plan.md`를 유지합니다. 작품 선정과 개인정보 제출은 요구하지 않았고 종이접기 모델은 이번 회차에 변경하지 않았습니다.
'''
    (R.parent/'docs/robust-v16.md').write_text(text,encoding='utf-8');p=R.parent/'README.md';s=p.read_text(encoding='utf-8');intro=f"**v16은 공개 자료를 재사용해 색 증강 비전모델과 작은 영역·전체 사진 특징의 판정층을 GPU 재학습했습니다.** 주 후보는 누락{m['hits']}/124건·오경보{m['false_alarms']}/30건(v15:58건·2건)입니다. {verdict} 기존v8을 자동 교체하지 않았습니다. [원인·작품별 비교·실행·남은 작업·개인정보 검사](docs/robust-v16.md)를 참고하세요.\n\n"
    if '**v16은 공개 자료' not in s:s=s.replace('**v15는 공개 합성',intro+'**v15는 공개 합성');p.write_text(s,encoding='utf-8')
    dump(out/'promotion-decision.json',{'promoted':False,'retained':'v8 research baseline','primary':'multiscale/ensemble','v15_joint_target_met_on_reused_test':target,'can_advance':False,'reason':verdict});print('Report and README updated',flush=True)
if __name__=='__main__':main()
