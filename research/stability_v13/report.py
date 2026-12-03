import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'pose_v6/.deps'))
from experiment import *

def main():
    out=ROOT/'results';main=read(out/'metrics.json');image=read(out/'image/metrics.json');var=read(out/'initialization-variance.json');iv=read(out/'image/variance.json');verify=read(out/'verification.json');v12=read(V12/'results/cycle/metrics.json')['cycle_guard_sim'];v8=read(R/'recall_v8/results/lego/comparison.json')['arms']['v8_retrained_development_threshold']['full_raw'];total=read(out/'models/complete.json')['seconds']+read(out/'image/complete.json')['seconds'];audit=read(out/'v12-audit.json');rows=[]
    def row(name,m,iou=None):
        return f"| {name} | {m['hits']}/124 | {m['false_alarms']}/30 | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} | {(m['positive_iou'] if iou is None else iou):.4f} |"
    rows += [row('v8 유지',v8,.1298529),row('v12 기본 초기값',v12)]
    for route,name in [('baseline-ensemble-original','v12 방식 3개 평균'),('baseline-ensemble-floor','v12 평균+정상90% 경계'),('stable_cnn-ensemble-original','v13 정상 억제·가중치 평균 CNN'),('stable_cnn-ensemble-floor','v13 사전 지정 주 후보'),('convex-ensemble-original','v13 볼록 픽셀 판정층'),('convex-ensemble-floor','볼록 픽셀+정상90% 경계')]:rows.append(row(name,main[route]))
    rows += [row('v13 후속 사진 전체 판정',image['image-ensemble-original']),row('v13 후속+정상90% 경계',image['image-ensemble-floor'])]
    per=[]
    for cat,m in image['image-ensemble-original']['by_category'].items():
        old=v12['by_category'][cat];con=image['image-ensemble-floor']['by_category'][cat];per.append(f"| {cat} | {old['hits']}/{m['missing']} · {old['false_alarms']}/5 | {m['hits']}/{m['missing']} · {m['false_alarms']}/5 | {con['hits']}/{m['missing']} · {con['false_alarms']}/5 | {m['category_mean_auc']:.4f} |")
    repetitions=[]
    for arm,label,source in [('baseline','v12 방식',main),('stable_cnn','v13 CNN',main),('convex','v13 픽셀 선형층',main),('image','v13 사진 전체 판정',image)]:
        for sv in SEEDS:
            m=source[f'{arm}-{sv}-original'];p=m['by_category']['Pig'];repetitions.append(f"| {label} | {sv} | {m['hits']}/124 | {m['false_alarms']}/30 | {p['hits']}/17 | {p['false_alarms']}/5 |")
    text='''# 최종 판정 안정성·작품별 오경보 개선 실험 v13

2026-11-28. **초기값에 따른 판정 차이는 크게 줄였지만, 작품별 정상·누락 구별은 해결하지 못했습니다. 기존 v8 연구 모델을 유지하며 자동 승인에 연결하지 않습니다.** 시연 작품은 정하지 않았고 Unity·AR·서버 승인 경로도 바꾸지 않았습니다.

## 결과를 먼저 읽기

후속 사진 전체 판정층은 세 초기값 모두 154장의 판정이 같았습니다. 전체 검출은 v12 기본 초기값 44/124건→61/124건, 정상 오경보는15/30건→13/30건입니다. 그러나 Pig 정상5장이 모두 오경보이고 v8의4/30건보다 많습니다. 정상 자료의90% 분위수를 경계 하한으로 적용하면23/124건·5/30건이 되어, 오경보 감소의 대가로 검출도 크게 줄었습니다. 이를 개선된 배포 모델로 채택하지 않았습니다.

첫 사전 지정 주 후보인 정상 억제 CNN+평균+경계 하한은13/124건·6/30건, 위치IoU0으로 실패했습니다. 이 결과를 지우거나 후속 후보를 처음부터 주 후보였던 것처럼 바꾸지 않았습니다. 후속은 첫 결과를 본 뒤 설계한 탐색입니다.

## 원인 분석

1. **정상 중앙값 근처의 경계:** v12의 여섯 작품 모두 정상 점수 IQR 보정 척도가 최솟값0.03에 걸렸습니다. 최종 경계도 정상 중앙값 근처였습니다. Elephant의 정상5장 중 정상 지원 자료의 최댓값을 넘은 것은1장이지만 판정 경계를 넘은 것은5장이었습니다. 서로 다른 작품에서 고른 경계를 그대로 옮길 때 문제가 생깁니다.
2. **임계값보다 점수 자체의 편차:** Pig는 초기값 세 개 사이에22장 중12장의 판정이 달랐습니다. 같은 임계값으로 바꾼 사후 진단에서도11장이 달랐습니다. 이번에 다른 작품까지 v12 방식을 반복하자154장 중80장이 달랐습니다. 최고점46개의 평균에 의존한 사진 판정과 작은 개발 자료의 epoch 선택이 결합돼 있습니다. 각 원인의 독립적인 인과 효과까지 분리한 것은 아닙니다.
3. **과도한 정상 억제:** 정상 높은 점수 벌점 강화, 양성 가중치 제한, 학습률·가중치 평균을 함께 적용한 CNN은 초기값 편차를 줄였지만0.5 기준 위치 검출이 사라졌습니다. 여러 변경을 묶은 실패이므로 특정 손실 항목 하나가 원인이라고 단정하지 않습니다.
4. **안정적인 오답도 존재:** 볼록 목적함수로 작은 판정층을 충분히 최적화하면 초기값 편차는 거의 없어졌지만 오류 구별은 자동으로 좋아지지 않았습니다. 후속 사진 전체 판정의 Pig AUC는0.4353, Elephant는0.4444입니다. 정상·누락의 순서 자체가 나빠 단순 임계값 조정만으로 해결할 수 없습니다. Scorpion은0.8261로 작품별 차이가 큽니다.

## 실제 GPU 학습

이전에 확보·검증한 공개 MAD-Real460장과 품질 필터를 통과한 MAD-Sim160장을 재사용했습니다. 새 사진이나 개인 자료를 수집하지 않았습니다. 합성은 v12 재현 대조군에 사용하고 새 CNN·선형 판정층은 실사진만 사용했습니다. 보유량과 실제 경사 학습량을 혼동하지 않으며 각 체크포인트의 사용 경로를 저장했습니다.

모든 fold에서 평가 작품과 다음 개발 작품을 경사 학습 및 학습 참조에서 제외했습니다. 나머지 네 작품의 정렬 성공 자료만 새 판정층 학습에 사용했습니다. 작품별 정상10장과 정상 참조는 추론 지원 자료입니다. 참조 없이 아무 작품이나 판정하는 zero-shot 모델은 아닙니다. 이미지별 구체적인 학습·지원 경로는 `results/models/folds.json`, `results/image/folds.json`에 있습니다.

- v12 재현 대조군: 기존11,905파라미터 CNN,24epoch, 개발 자료로 epoch 선택. 6작품×3초기값=18개.
- 새 CNN: 같은 크기, 정상 top46 벌점0.1→0.5, 양성 가중치 상한50→10, Dice가중치0.5→0.25, 학습률0.0005,32epoch. 마지막25~32epoch의 가중치를 평균하며 최적 epoch를 고르지 않음.18개.
- 볼록 픽셀층: 고정 비전 특징9채널과3×3평균9채널의19파라미터 로지스틱층. 실사진의 고정된 양성·무작위 음성·높은 차이 음성 픽셀을 GPU float64 LBFGS로 학습. L2를 포함한 목적함수의 수렴과 초기값 영향을 확인.18개.
- 후속 사진 전체 판정층: 픽셀 지도의 상위 점수만 쓰지 않고 고정 특징의 평균·표준편차·90%분위수·상위46점·주변평균·큰 차이 영역 비율54개와 작품별 정상 대비54개를 사용.109파라미터 로지스틱층에 작품별 정상/누락 순위 손실을 추가. 규제강도0.01/0.1/1.0을 개발 AUC·BCE로 선택.6작품×3초기값×3규제강도=54개.

총108개 체크포인트를 CUDA GPUTiSUPER GPU에서 학습했습니다. **사전학습 ResNet18 백본은 고정했으며 백본 전체 미세조정이 아닙니다.** CNN36개와 작은 선형층72개입니다. 학습 및 해당 스크립트 처리 시간 합계는 TOTAL_SECONDS초로, 고정 특징 캐시를 재사용한 소규모 학습입니다. 원본 영상이나 거대 비전 모델을 장시간 학습한 것으로 표현하지 않습니다.

각 단계에서 모든 모델과 개발 경계 선택을 마친 뒤 해당 단계의 평가 작품을 계산했습니다. 초기값별로 같은 자료 순서를 사용했습니다. 평균 후보는 특정 초기값을 골라 쓰지 않고 세 출력을 평균합니다. [Deep Ensembles 연구](https://arxiv.org/abs/1612.01474)를 참고했으나 불확실성 확률 보정이 검증됐다는 뜻은 아닙니다.

## 전체 비교

누락124장·정상30장 전체 원점수 기준입니다. 실제 추론에서 정렬 실패23장은 재촬영을 요구하며 판정은null입니다. 보류를 정상 정답으로 세지 않았습니다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품별 평균 AUC | 위치IoU |
|---|---:|---:|---:|---:|---:|
MAIN_ROWS

후속 기본 후보의 정렬 성공131장 부분은48/108건·오경보6/23건입니다. 보수적인 경계는13/108건·1/23건입니다. 전체 수치와 성공 부분 수치를 섞지 않습니다.

후속 위치 지도는 v12 방식으로 학습한 세 대조군의 평균을 그대로 사용합니다. 전체 판정층을 새로 학습해 위치IoU가 좋아졌다는 주장이 아닙니다. 사진 판정과 위치 안내가 서로 불일치할 수 있고 부품ID·수정 순서도 아직 검증하지 않았습니다.

## 다른 작품과 Pig

각 셀은 `누락 검출 · 정상 오경보`입니다.

| 작품 | v12 기본 | v13 사진 전체 | v13 보수 경계 | v13 AUC |
|---|---:|---:|---:|---:|
PER_ROWS

Pig의 비교는 v8 4/17건·0/5건, v12 기본9/17건·1/5건, v13 후속17/17건·5/5건입니다. 마지막 수치는 모두 오류라고 하는 경계이므로 높은 검출만으로 성공으로 보지 않습니다. 보수 경계는7/17건·2/5건으로 v12 기본보다 나쁩니다. 다른 작품에서 얻은 개선을 Pig 개선으로 표현하지 않습니다.

## 초기값 편차

| 방식 | 초기값 | 전체 검출 | 전체 오경보 | Pig 검출 | Pig 오경보 |
|---|---:|---:|---:|---:|---:|
REPEAT_ROWS

원래 경계에서 초기값 간 판정이 달라진 사진 수는 v12 방식80/154 → 새 CNN38/154 → 볼록 픽셀층0/154 → 사진 전체 판정층0/154입니다. 사진 전체 점수의 초기값 표준편차 평균은 약2.93e-7입니다. 동일 자료·동일 순서에서 초기 가중치만 바꾼 결과로, 재촬영·자료 재추출·다른 GPU·다른 데이터 분할의 안정성을 보장하지 않습니다. 평균 모델 하나에는 초기값 편차가 없다고 단순 선언하지 않고 개별 모델들을 비교했습니다.

v12 기본 재현은154장의 판정이 같고 선택 epoch도 같지만 비트 단위로 동일하지 않았습니다. 최대 점수 차이는 약0.001595, 최대 양성IoU 차이는 약0.000048입니다. 이를 숨기거나 완전 동일 재현으로 표시하지 않았습니다.

## 실행 방법과 검증

프로젝트 루트의 기존 GPU 가상환경을 사용합니다. 추론에는 해당 작품·기대 단계의 정상 참조가 필요하며 아래 Pig 통계는 공개 연구용입니다. 새로운 작품에 그대로 적용해 성능이 보장되는 것은 아닙니다.

```powershell
.\\.venv-gpu\\Scripts\\python.exe research/stability_v13/verify.py
# 후속 사진 전체 판정 + v12 방식 평균 위치 지도
.\\.venv-gpu\\Scripts\\python.exe research/stability_v13/predict_image.py photo.jpg --reference normal.jpg --work Pig
# 오경보 억제 경계 비교: 누락 검출 손실에 유의
.\\.venv-gpu\\Scripts\\python.exe research/stability_v13/predict_image.py photo.jpg --reference normal.jpg --work Pig --route image-ensemble-floor
# 첫 사전 지정 후보도 그대로 보관
.\\.venv-gpu\\Scripts\\python.exe research/stability_v13/predict.py photo.jpg --reference normal.jpg --work Pig
```

재학습 순서는 `audit.py` → `train.py` → `evaluate.py` → `train_image.py` → `verify.py`입니다. 이전 v12 캐시와 공개 원본이 필요합니다. 완료된 결과는 덮어쓰기를 거부하므로 별도 실험 버전에서 재현해야 합니다. 새 폴더에는 코드·설정·학습 사용 경로·개발 선택·모든 비교 결과를 저장했습니다.

검증은 MODELS개 모델의 실제 가중치 변경, 점수 SCORES개, 양성 위치 마스크 MASKS개 재계산과 실제 사진 CLI CLI_COUNT건을 포함합니다. 개발 기준 재선택, 평가/개발 작품 경사 제외, 원본 데이터 해시, 기존 v8·v12 ZIP 해시를 확인했습니다. 실제 출력은 `source=actual_model_inference`, `status=uncertain`, `can_advance=false`이고 정렬 실패는 `missing_candidate=null`입니다. 임의 결과나 자동 승인을 반환하지 않습니다.

## 개인정보·공유·제약

개인 사진 학습, 계정 정보 제출, 외부 추적, 업로드는 하지 않았습니다. 생성 파일과 체크포인트 메타데이터에서 알려진 로컬 사용자명·프로필·컴퓨터명 일치0건입니다. 알려진 문자열 검사이며 모든 유형의 개인정보 탐지를 보장하지 않습니다. 공유ZIP은 코드·가중치·결과·라이선스만 포함하고 원본 사진·특징 캐시·가상환경·로그를 제외합니다. 공유용 코드/가중치 묶음은 로컬에만 생성하며 업로드하지 않습니다.

공개 원본과 조건은 [MAD 공식 저장소](https://github.com/EricLee0224/PAD)에 있습니다. 데이터 CC BY-NC-SA4.0 조건은 유지합니다. 이번에는 새 자료를 확보하지 않았고 종이접기 오접기 모델도 학습하지 않았습니다.

v8은 제외 작품의 정상 사진을 경사 학습에 포함한 과거 조건이므로 v13과 동등한 완전 미학습 작품 비교가 아닙니다. 같은154장 시험을 여러 버전에서 반복 사용했고, 이번 후속 설계도 첫 결과를 본 뒤 이뤄졌습니다. 정상은 작품별5장뿐이며 공개 데이터의 물리적 조립/촬영 회차 독립성도 확인되지 않았습니다. 점수 순위와 오경보 개선은 새로운 촬영 회차로 확인해야 합니다.

## 다음에 필요한 개선

초기값 안정화와 오류 구별 능력을 분리해 관리해야 합니다. 기존 자료에서 학습 횟수만 늘리기보다 정상 시점/조명 변화와 실제 부품 제거의 차이를 직접 분리할 자료가 필요합니다. 시연 작품을 정하기 전에도 여러 작품에 대해 같은 카메라 위치의 `정상→부품1개 제거→복구` 묶음, 부품을 제거하지 않은 `시점/조명 변화` 정상 묶음, 가림 때문에 해당 부품이 보이지 않는 보류 사례를 준비할 수 있습니다. 각 묶음에는 익명 작품ID·조립회차ID·정상 참조ID·누락 부품 위치 마스크·가시성 여부를 기록하고 회차 단위로 학습/시험을 나누어야 합니다. 사람 얼굴·이름·주소·GPS/EXIF는 제외합니다. 기존 촬영표 `docs/target-error-capture.md`와 `docs/capture-plan.md`를 사용할 수 있습니다.
'''
    for key,val in {'TOTAL_SECONDS':f'{total:.2f}','MAIN_ROWS':'\n'.join(rows),'PER_ROWS':'\n'.join(per),'REPEAT_ROWS':'\n'.join(repetitions),'MODELS':str(verify['models']),'SCORES':str(verify['scores']),'MASKS':str(verify['positive_masks']),'CLI_COUNT':str(verify['cli'])}.items():text=text.replace(key,val)
    (R.parent/'docs/stability-v13.md').write_text(text,encoding='utf-8');readme=R.parent/'README.md';s=readme.read_text(encoding='utf-8');intro='**v13 최종 판정 안정화 GPU 재학습을 완료했지만 기존 v8을 유지합니다.** 사진 전체 판정층은 세 초기값에서154장의 판정이 같았고, v12 대비 검출44→61/124건·오경보15→13/30건입니다. 그러나 Pig 정상5장 모두 오경보이고, 보수 경계는23건·5건으로 검출이 크게 줄었습니다. 사전 지정 CNN 후보 실패와 총108개 체크포인트, 실행·검증·공유 기록을 [v13 보고서](docs/stability-v13.md)에 기록했습니다. 사전학습 백본은 고정했으며 시연 작품 선택·자동 승인은 하지 않았습니다.\n\n'
    if '**v13 최종 판정 안정화' not in s:s=s.replace('**v12는 누락 신호 보존',intro+'**v12는 누락 신호 보존');readme.write_text(s,encoding='utf-8')
    dump(out/'promotion-decision.json',{'promoted':False,'retained':'v8 research baseline','preregistered_primary':'stable_cnn-ensemble-floor failed','exploratory_followup':'image-ensemble-original','reason':'Initialization variance reduced; Pig normal5/5false alarms and overall13/30 exceed v8. Floor loses recall. No automatic or category-specific replacement.','can_advance':False});print('report and README updated',flush=True)
if __name__=='__main__':main()
