"""Write measured results and remaining limits; preserve all controls."""
from common import *
from decision import aggregate

def row(name,m):return f"| {name} | {m['hits']}/{m['missing']} | {m['false_alarms']}/{m['normal']} | {m['macro_f1']:.4f} | {m['category_mean_auc']:.4f} |"

def main():
    out=ROOT/'results/lego';d=read(out/'comparison.json');diagnosis=read(ROOT/'diagnosis.json');folds=read(out/'folds.json');v3=read(R/'target_errors_v3/results/lego/comparison.json');verify=read(ROOT/'verification.json');runtime=read(out/'started.json');mainarm='v8_retrained_development_threshold'
    names={'v7_original':'v7 원래 기준','v7_development_threshold_only':'v7 가중치 + 개발 임계값만 변경','v8_retrained_development_threshold':'v8 재학습 + 개발 임계값','v8_retrained_normal_p95_control':'v8 재학습 + 정상95백분위 대조'}
    table='\n'.join([row('v3',d['previous_v3'])]+[row(names[k],d['arms'][k]['full_raw']) for k in names]);categories=[]
    for cat in sorted({r['category'] for r in d['rows'][mainarm]}):
        record={'category':cat,'v3':aggregate([r for r in v3['rows'] if r['category']==cat])}
        for k in names:record[k]=aggregate([r for r in d['rows'][k] if r['category']==cat])
        categories.append(record)
    dump(out/'per-category.json',categories)
    cat_table='\n'.join(f"| {r['category']} | {r['v3']['hits']} | {r['v7_original']['hits']} | **{r[mainarm]['hits']}/{r[mainarm]['missing']}** | {r['v3']['false_alarms']} / {r['v7_original']['false_alarms']} / {r[mainarm]['false_alarms']} |" for r in categories)
    zero_table='\n'.join(f"| {r['category']} | {r['v7_threshold']:.4f} | {r['missing_score_max']:.4f} | {r['auc']:.4f} |" for r in diagnosis['categories'] if r['v7_hits']==0)
    threshold_table='\n'.join(f"| {f['held_out']} | {f['threshold']:.4f} | {f['p95_control_threshold']:.4f} | {f['selected_epoch']} |" for f in folds)
    a=d['arms'][mainarm]['full_raw'];s=d['arms'][mainarm]['aligned_subset_raw'];old=d['arms']['v7_original']['aligned_subset_raw']
    text=f'''# 레고 누락 미검출·임계값 분석과 GPU 재학습 v8

2026-11-28. **공개 MAD-Real 자료로 사진 단위 판정층을 GPU 재학습했다. 동일154장 연구 비교에서 누락44/124건·정상 오경보4/30건으로, v3의37건·6건과 v7의22건·3건보다 검출/오경보의 균형이 개선됐다.** 검출0건이던 Elephant·Pig·Unicorn은9·4·7건이 됐다. 실제 작품은 미정이며 기존 원본 모델과 결과는 보존했다.

## 검출0건의 직접 원인

v7의 세 작품군은 **모든 누락 사진의 점수가 임계값보다 낮았다.** 순위를 잘 구분하는 것과 적용할 판정 기준을 정하는 것은 별개다.

| 작품군 | v7 임계값 | 실제 누락 최고점 | 작품군 AUROC |
|---|---:|---:|---:|
{zero_table}

Elephant는 AUROC0.9889로 시험 정상/누락의 상대 순위는 잘 나눴지만, 정상 보정 사진의95백분위0.8274보다 누락 최고점0.8062가 낮았다. 정상 보정 집단과 시험 정상 집단의 점수 분포가 달랐다. 이것이 임계값 때문에 검출이0건이 된 명확한 수치상 근거다. 시험 정상 점수만으로 새 임계값을 고르지는 않았다.

원인을 더 나누면 다음과 같다.

1. 정상10장의95백분위는 높은 한두 점에 매우 민감하다. Unicorn의 높은 정상 보정 점수 상위2장은 둘 다 정렬 실패였고,10장 중6장이 정렬 실패였다. 반면 Elephant/Pig는 보정10장 모두 정렬에 성공했으므로 정렬 실패만 제거하면 모두 해결된다고 볼 수 없다.
2. v7의 범주별 IQR 정규화와 작은 표본의 leave-one-out 보정은 점수 변동을 키울 수 있다. 자신을 정상 기준에 포함시키는 진단을 해도 Unicorn 임계값은0.9952로 여전히 높았다. 자기 사진을 기준에 넣어 점수를 낮추는 방식은 편향되므로 개선안으로 사용하지 않았다.
3. 작은 표본·많은 특징·복잡한 판정층에서 범주별 점수 척도가 불안정했다. v7에 개발 임계값만 이식하면 전체 검출은22→12건으로 오히려 줄었다. 한 범주의 기준을 다른 범주에 전달하는 문제도 있어, 순위 학습·보정 안정화와 기준 변경을 함께 평가해야 했다.

`research/recall_v8/diagnosis.json`에는 각 보정 사진의 점수/정렬 여부와 세 작품군의 누락 점수 범위를 기록했다. 개별 특징별 인과 기여를 모두 분리한 실험은 아니다.

## 구현·학습 변경

기존 정상 대비 특징의 척도를 **범주별 분산과 학습 범주 정상들의 분산을 섞어** 안정화했다. 낮은 분산이 작은 차이를 과도하게 키우지 않도록 바닥값과 clipping을 적용했다. 자신을 기준으로 쓰지 않는 leave-one-out 처리는 유지했다. 시험/개발 자료는 pooled 통계 학습에 사용하지 않았다.

GPU 판정층에는 클래스/작품군 균형 BCE, 누락 클래스1.5배 가중, 같은 작품군의 누락 점수를 정상보다 높이는 pairwise ranking 손실을 함께 적용했다. 라벨 smoothing·입력 dropout·정규화를 추가하고 MLP 숨김층을16→8로 줄였다. 실제 오류 사진을 정상으로 바꾸거나 임의 오류 이미지를 만들지 않았다.

임계값은 **개발 작품군의 실제 정상5장+정상 보정10장+실제 누락 사진**에서 정한다. 정상 오경보20% 이하 후보 중 F2가 가장 높은 지점을 선택한다. F2는 누락 검출을 정밀도보다 더 중시하는 선택 지표다. 동률이면 오경보, AUC, BCE 순으로 선택한다. 시험 정답으로 임계값을 조정하지 않았으며 여섯 모델과 기준을 모두 잠근 뒤 시험을 실행했다. 개발에서20% 이하였다는 조건이 새 사진의 오경보율을 보장하지는 않는다.

| 작품군 | 새 개발 임계값 | 새 모델의 정상95백분위 대조 | 선택 epoch |
|---|---:|---:|---:|
{threshold_table}

서로 다른 모델의 점수 척도가 다르므로 v7과 v8의 임계값 숫자 크기만으로 품질을 비교하지 않는다. 이번 선정은 새 정상95백분위 값을 낮추는 임의 조정이 아니라, 별도 개발 오류/정상 자료를 이용한 규칙이다. 정렬 실패는 연구 전체 비교에만 원시 점수를 쓰며 기본 추론에서는 재촬영 보류한다.

## 공개 자료와 실제 GPU 작업량

새 다운로드 없이 기존 공개 MAD-Real460장의 특징과 분할을 재사용했다. 실제 누락124장을 포함하는 여섯 작품군이며 원래 정상 fit246장·보정60장·평가154장이다. 각 outer fold에서 held/dev 오류를 제외한 네 작품군의140~144개 예로 판정층을 학습했다. 정상 보정40개도 그 안에 포함된다.

v7의24개 내부 위치 모델이 만든 교차 예측 특징을 재사용했다. 각 내부 모델은 자신의 예측 대상 오류 사진과 바깥 시험/개발 오류 사진을 학습하지 않았다. 이 분할·pixel hash·체크포인트를 다시 검증했다. 기존 ImageNet encoder와 최종 위치 모델은 바꾸지 않았다.

**{runtime['gpu']}에서 linear/MLP8 두 후보×6fold×300epoch를 실제 GPU 학습했다.** 선택 모델은 모두MLP8이며 약993개 파라미터다. 학습/선정/평가 스크립트 시간은 **{d['seconds']:.2f}초**다. 이미 추출된 숫자 특징 위의 작은 모델이므로 빠르며, 대형 비전 backbone 전체를 새로 미세조정한 작업은 아니다.12개 후보 모두 CUDA gradient와 가중치 변경을 확인했다. 재학습 후 성능 수치를 보고 다시 튜닝하지 않았다.

## v3·v7 비교와 대조 실험

전체154장 동일 사진·라벨 비교다. 정렬 실패23장에도 연구 비교용 identity 변환 점수가 들어 있으므로 이 표를 운영에서154장 모두 승인/거부한 결과로 해석하면 안 된다.

| 모델/기준 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품군 평균 AUROC |
|---|---:|---:|---:|---:|
{table}

v7에서 임계값만 변경한 대조군은12건에 그쳤다. 새 가중치에 예전 정상95백분위 규칙을 적용하면23건이다. **새 가중치와 개발 기준을 결합한44건이 가장 좋았다.** 새 가중치의 AUROC0.7219는 v7의0.6791보다 높으며, 임계값만 바꾸면 AUROC는 변하지 않는다. 따라서44건 전부를 임계값 조절만의 성과 또는 학습만의 성과로 돌리지 않는다.

새 모델의 누락 재현율은 **{a['recall']*100:.2f}%**, 누락이라고 표시한 것 중 실제 누락 비율은 **{a['precision']*100:.2f}%**다. 높은 정밀도만 보고 완성됐다고 판단하면 안 된다. 전체 누락80건을 놓쳤으며 정상4건을 잘못 표시했다. AUC0.722를 정확도72.2%라고 부르지 않는다.

| 작품군 | v3 검출 | v7 검출 | v8 검출/누락 수 | 정상 오경보 v3/v7/v8 (각5장) |
|---|---:|---:|---:|---:|
{cat_table}

검출0건인 작품군은 없어졌지만 Scorpion은2/23건이고 Parrot은 v7보다1건 줄었다. v3보다도 Bird/Parrot의 검출은 낮다. 모든 작품군에서 이전 모든 버전을 앞선 것은 아니다.

정렬 성공131장만 비교하면 v7 **{old['hits']}/108→v8 {s['hits']}/108**, 정상 오경보 **{old['false_alarms']}/23→{s['false_alarms']}/23**이다. 정렬 실패23장(누락16·정상7)은 계속 `score=null`, `status=needs_retake`다. 위치 모델을 보존해 전체 누락124장의 위치IoU **{d['localization']['mean_missing_iou']:.4f}**, coarseAP **{d['localization']['mean_missing_coarse_ap']:.4f}**는 동일하다.

## 검증과 실행

저장 점수/판정308건(두 v8 임계값 실험군), 원시 특징154건, 실제 누락 마스크IoU124건, 개발 임계값12개 재계산을 통과했다. 최대 저장 점수 차이는{verify['max_saved_score_delta']:.1f}이다.24개 내부 분할,12개 GPU 후보의 가중치 변경, 실제 정상/누락 CLI12건, 정렬 실패23건 재촬영, 이전 v3/v7 결과와 ZIP 보존을 확인했다. `research/recall_v8/verification.json`, `results/lego/selection-lock.json`, `selection-*.json`, `comparison.json`, `per-category.json`에 근거가 있다.

프로젝트 루트에서 실행한다. 이 PC에서는 기존 프로젝트 전용 OpenCV/NumPy를 재사용한다.

```powershell
# 새 환경에서만: GPU PyTorch 환경을 먼저 준비하고 프로젝트 폴더에 추가 의존성 설치
.\\.venv-gpu\\Scripts\\python.exe -m pip install --no-deps --target research/recall_v8/.deps -r research/recall_v8/requirements-pose.txt
# photo.jpg/normal.jpg는 직접 지정할 입력 예시
.\\.venv-gpu\\Scripts\\python.exe research/recall_v8/run.py predict photo.jpg --reference normal.jpg --category Elephant
# 원본 공개 자료와 이전 특징/모델이 있는 전체 프로젝트에서 검증
.\\.venv-gpu\\Scripts\\python.exe research/recall_v8/run.py verify
```

범주는 Bird/Elephant/Parrot/Pig/Scorpion/Unicorn이며 실제 시연 작품 선정이 아니다. 참조 사진은 같은 작품·상태·가까운 시점이어야 한다. 원실험에서는 fit 정상 후보8장 중 참조를 선택했고 CLI는 지정한 참조를 쓰므로 다른 참조에서는 점수가 달라진다. 범주 이름만 붙여 임의 작품에 적용하는 방식은 검증되지 않았다.

`run.py train`은 기존 결과 덮어쓰기를 거부한다. 새 실험은 별도 버전에서 실행한다. 학습에는 v7의 교차 특징/가중치/분할이 필요하고 전체 검증에는 v6특징 cache와 MAD 원본·마스크도 필요하다. ZIP 추론은 새 코드·가중치·정상 보정 숫자 통계로 실행 가능하며 입력 사진 두 장과 설치된 라이브러리를 별도로 준비한다.

실제 모델 결과도 `source=model`, `status=uncertain`, `can_advance=false`다. `--research-fallback`은 실패 정렬의 비교용 점수 출력 옵션이며 승인 기능이 아니다. 서버·Unity·APK의 자동 승인 모델로 교체하지 않았다.

## 남은 작업과 해석 제한

같은 평가셋을 반복 사용한6개 모델 합산이며 독립적인 새 제작 회차 시험이 아니다. 정상 fit/calibration 지원을 허용하므로 완전히 미지의 작품을 무지원으로 판단한 결과도 아니다. 새 정상/누락 촬영 회차를 분리한 평가가 필요하다. Scorpion의 가림·반복 부품과 참조 대응을 추가 조사하고, 정상 카메라 변화와 실제 누락을 구분할 공개/직접 촬영 쌍을 확보해야 한다. 임계값을 더 내리면 해결된다고 단정할 수 없다.

현재는 2D affine 정렬과 중앙80% crop의 시각적 차이 비교다. 부품ID·정확한3D 자세·단계별 조립 정답·수정 완료 검증이 아니다. 작품 결정 후 실제 정상→부품 제거→복구 사진, 제거 부품/마스크, 시점·가림·조립 회차를 기록하고 회차 단위로 분리하는 [직접 촬영 계획](target-error-capture.md)을 적용해야 한다.

## 개인정보·보관

외부 학습·추적·업로드·개인정보 제출 없이 프로젝트 내부에서 실행했다. 사용자 사진·문서·계정정보를 학습에 넣지 않았고 모델에는 데이터셋 상대 경로와 숫자 특징만 기록했다. 알려진 사용자명·PC명·개인 홈 경로 검출0건이다. 알려지지 않은 모든 식별자나 PC 전체를 검사했다는 뜻은 아니다.

`run.py release`는 `dist/recall-v8-release.zip`을 만든다. 코드·가중치·숫자 특징·분할/비교 기록·문서·라이선스만 포함하며 원본 미디어·로그·cache·가상환경·의존성 폴더·자격증명·Git 이력은 제외한다. 전체 프로젝트 폴더를 그대로 공개 가능한 것으로 표시하지 않는다. 이전 v7 ZIP은 보존한다.

자료 출처는 [MAD-Real 공식 저장소](https://github.com/EricLee0224/PAD), 데이터 이용조건은CC BY-NC-SA4.0이다. 모델 학습과 판정 기준 선택을 분리하고 학습과 같은 자료로 기준을 맞추지 않는 원칙은 [scikit-learn 임계값 선택 문서](https://scikit-learn.org/stable/modules/classification_threshold.html)를 참고했다. 구현은 별도 PyTorch이며 scikit-learn 학습기를 실행한 것은 아니다. TorchVision/OpenCV 라이선스 고지는 ZIP에 함께 보관한다.
'''
    (R.parent/'docs/recall-v8.md').write_text(text,encoding='utf-8');print('report written',flush=True)
if __name__=='__main__':main()
