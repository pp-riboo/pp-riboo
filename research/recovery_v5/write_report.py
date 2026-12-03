"""Generate evidence-based findings after training and independent saved-model checks."""
from common import *

def main():
    o=read(ROOT/'results/origami/comparison.json');l=read(ROOT/'results/lego/comparison.json');v=read(ROOT/'verification.json');assert v['all_checks_passed']
    selection=read(ROOT/'results/origami/selection.json');diagnostic=v['checks']['lego'];ranking=read(ROOT/'patch-ranking-diagnosis.json');previous=read(R/'pretraining_v4/results/origami/comparison.json')
    distribution={}
    for r in previous['rows']:distribution[r['self_supervised']]=distribution.get(r['self_supervised'],0)+1
    diagnosis={'origami':{'observed':['v4 restarted ImageNet rather than continuing better v2 encoder','v4 self-supervision loss fell while macro-F1 fell versus ImageNet control','global feature standard deviation stayed nonzero; no evidence of complete constant-vector collapse'],
                          'v4_top_two_prediction_count':distribution.get(13,0)+distribution.get(14,0),'evaluation_count':len(previous['rows']),
                          'hypotheses':['objective mismatch with semantic neighbor discrimination','small imbalanced sample and updating every block may distort useful neighborhoods'],
                          'intervention':'v2 teacher initialization, fixed earlier layers, weak views and teacher cosine anchoring, epoch-zero development fallback',
                          'new_training_exceeds_best_prior_on_development':o['promote_based_on_development']},
               'lego':{'v3_mean_auc':l['previous_v3']['category_mean_auc'],'v4_mean_auc':l['previous_v4']['category_mean_auc'],
                       'observed':['v4 ranking improved even though thresholded recall fell; not a uniform decline','v4 selected epochs all <=10 of30; final dev location IoU zero in5of6folds','v5 trained head improves its own frozen patch control but does not beat previous stronger models'],
                       'hypotheses':['10 normal calibration images give unstable operating points under view shift','same-coordinate reference subtraction confounds view displacement with defects','globally matched normal patches lose expected part-position context'],
                       'measured_patch_distance':diagnostic,'spatial_peak_diagnosis':{k:value for k,value in ranking.items() if k!='rows'},
                       'rejected_simple_explanation':'Errors generally do not have lower distance than other pixels: only 1 of124. Poor peak localization and cross-image ranking are observed instead.'},
               'causal_limit':'Several training changes were bundled; hypotheses are not individually proven causal effects. All performance uses reused exploratory benchmarks.'}
    dump(ROOT/'diagnosis.json',diagnosis)
    lego_rows='\n'.join(f"| {name} | {r['hits']}/{r['missing']} ({100*r['hits']/r['missing']:.2f}%) | {r['false_alarms']}/{r['normal']} ({100*r['false_alarms']/r['normal']:.2f}%) | {r['macro_f1']:.4f} | {r['category_mean_auc']:.4f} |" for name,r in [('이전 v3',l['previous_v3']),('직전 v4',l['previous_v4']),('이번 방식의 판정층 학습 전 대조군',l['untrained_patch_control']),('이번 v5 학습 후보',l['current'])])
    origami_rows='\n'.join(f"| {name} | {100*r['accuracy']:.2f}% | {r['macro_f1']:.4f} |" for name,r in [('ImageNet 초기 특징',o['previous_v4']['imagenet']),('직전 v4 자기지도 특징',o['previous_v4']['self_supervised']),('기존 우수 v2 특징',o['previous_v4']['previous_v2_supervised']),('이번 v5 학습 후보',o['current'])])
    text=f'''# 성능 하락 분석과 보존 중심 GPU 재학습 v5

2026-11-28. 작품을 정하지 않고 기존 공개 자료로 종이접기 특징 모델과 레고 부품 누락 모델을 다시 학습했다. **종이접기는 직전 v4에서 떨어진 특징 품질을 회복했지만 기존 우수 v2를 넘는 개발 성능을 얻지 못했다. 레고는 새 방식 자체의 대조군보다 좋아졌으나 이전 모델을 대체할 종합 개선에는 실패했다.** 기존 모델은 유지한다. 새 데이터 다운로드·실제 작품 확정·서버/Unity/APK 교체는 하지 않았다.

## 종이접기 하락 원인

직전 v4는 기존 우수 v2 가중치에서 이어 학습한 것이 아니라 ImageNet 초기 가중치에서 새로 자기지도 학습했다. 따라서 v2 대비 하락을 모두 ‘추가 학습으로 기존 지식을 잊었다’고 설명하면 부정확하다. 출발점과 목적함수 자체가 달랐다.

v4의 자기지도 손실은 14.93→10.28로 줄었지만 동일 kNN 특징 검사의 Macro-F1은 ImageNet 초기 0.2493→0.2269로 떨어졌다. 평가 930장 중 큰 두 범주인 mammal/other로 예측한 사진은 530장이었다. 일부 작은 범주의 손실을 큰 범주의 적중 증가가 가려 전체 정확도는 거의 같았다. 이는 손실 최소화와 범주별 구분 능력이 같은 목표가 아님을 보여 준다. 특징 표준편차는 초기 0.0249, v4 0.0276으로 모두 0이 아니므로 모든 사진이 같은 벡터가 되는 완전한 붕괴라고 단정하지 않는다.

작은 자료에서 모든 블록을 바꾼 점과 형태 구분을 보존하지 않는 목적함수가 가능한 원인이다. 각 요인의 인과 효과를 따로 분리한 실험은 아니므로 가설로 남긴다.

## 종이접기 개선 방법과 결과

기존 우수 v2 encoder를 초기값이자 고정 teacher로 사용했다. teacher가 원본 사진에서 계산한 특징을 약하게 변형한 두 뷰의 student 특징이 유지하도록 학습했다. 앞쪽 블록과 BN 통계는 고정하고 **layer4만 GPU 역전파**로 조정했다. 새 신경망 분류층이나 실제 오접기 정답은 만들지 않았다.

기존 fit 3,303장만 학습에 사용했다. 개발 572장과 평가 930장은 model_id로 분리했다. 학습률 3e-6/1e-5 두 후보를 각각 12 epoch 실행했다. 개발셋 kNN Macro-F1로 후보와 epoch를 정하고 선택된 학습 후보만 평가했다. 초기 가중치(epoch0)를 대조군으로 포함하고 개발 성능을 넘지 못하면 이전 가중치를 유지하는 규칙을 먼저 정했다.

| 동일 k=10, temperature=0.1 특징 검사 / 930장 | 형태 정확도 | 형태 Macro-F1 |
|---|---:|---:|
{origami_rows}

선택된 학습 후보는 lr={o['selected_lr']}, {o['selected_epoch']} epoch다. 앞 블록이 동일하게 유지됐고 layer4의 부동소수점 텐서 {o['proof']['changed_encoder_tensors']}개가 실제 바뀌었음을 검증했다. 개발 Macro-F1은 초기 v2 **{selection['epoch_zero_development']['macro_f1']:.4f}**, 새 후보 **{selection['trained_candidate']['development_macro_f1']:.4f}**로 기존 모델을 교체하지 않는다.

직전 v4 대비 회복에는 더 좋은 v2 초기값으로 돌아온 영향이 크다. 기존 v2 대비 평가 Macro-F1의 약 0.001 차이를 의미 있는 향상으로 주장하지 않는다. **이 표는 형태를 이용한 특징 품질 검사이며 오접기 정확도가 아니다.** 실제 오류 라벨이 없으므로 `fold_error_source=unavailable`, `fold_error_score=null`을 유지한다. teacher 보존을 이용하는 전이학습 개념은 [Learning without Forgetting](https://arxiv.org/abs/1606.09282)을 참고했으며 해당 논문의 정확한 재현 실험은 아니다.

## 레고 하락 원인

v3→v4에서 누락 검출은 37→16건으로 줄었지만 정상 오경보도 6→1건으로 줄었다. 오류 사진에 더 높은 점수를 매기는 작품군 평균 AUC는 **0.5320→0.6199**로 오히려 높아졌다. 즉 모든 판별 능력이 악화한 것은 아니다. 작품군당 별도 정상 사진 10장의 95백분위로 정한 임계값과 정상 촬영 시점 차이에 따른 보수적인 판정 지점도 영향을 주었을 가능성이 있다. 10장으로 설정한 95백분위가 실제 오경보 5%를 보장하지 않는다.

v4는 학습 손실이 약 0.88~0.94에서 0.19~0.23으로 감소했어도 모든 fold의 선택 epoch가 10 이하였고 마지막 개발 위치 IoU는 6개 중 5개가 0이었다. 다른 작품군으로의 위치 일반화가 부족했다. 정상 사진과 검사 사진의 같은 좌표를 비교하면 카메라 시점 차이를 오류로 오해할 수 있다는 가설을 세웠다.

## 레고 개선 방법과 결과

같은 좌표 비교 대신 여러 정상 fit 사진의 작은 영역 중 특징이 가까운 영역을 찾았다. ImageNet ResNet18 특징 추출기는 고정했다. 중앙 80%를 정사각형으로 잘라 256px로 확대하고 layer2/3 특징을 결합한다. crop은 실제 정답 위치를 보지 않고 모든 사진에 같은 규칙으로 적용한다. 124개 누락 사진 모두 crop 안에 양성 마스크 일부가 남았지만, 이것이 전체 오류 영역이 모두 보존됐다는 뜻은 아니다.

정상 bank에는 해당 작품군의 fit 정상 사진만 들어간다. fit 정상 사진 자신의 특징을 찾을 때는 해당 사진 전체를 bank에서 제외했다. 검사 특징·가까운 정상 특징과의 차이·거리를 입력으로 쓰는 **769→64→1 오류 판정층을 GPU로 학습**했다. 레고 encoder 전체를 다시 미세조정했다고 표시하지 않는다. 실제 누락 마스크의 양성 위치, 무작위 정상 위치, 거리값이 큰 어려운 음성 위치를 균형 있게 사용했다. 6개 fold ×60 epoch, epoch당 8 batch다. 개발 AUC와 균형 정확도의 평균으로 checkpoint를 선택했다. 정상 패치 비교 개념은 [PatchCore 공식 구현](https://github.com/amazon-science/patchcore-inspection)을 참고했지만 별도 학습층과 전처리가 있어 PatchCore 정식 재현이 아니다.

| 동일 154장, 같은 fold | 누락 검출 | 정상 오경보 | Macro-F1 | 작품군 평균 AUC |
|---|---:|---:|---:|---:|
{lego_rows}

판정층 학습 전 대조군과 비교하면 학습이 도움이 됐으나, **이전 v3보다 누락 검출은 낮고 오경보는 높으며 v4보다 AUC도 낮다. 새 모델을 개선판으로 채택하지 않는다.** 위치 평균 IoU는 {l['current_missing_iou']:.4f}로 낮아 3D·AR 오류 위치 안내에 쓰지 않는다.

추가 진단에서 누락 124장 중 정답 오류 영역의 평균 정상 패치 거리값이 그 밖 영역보다 작았던 사진은 **{diagnostic['error_region_distance_lower_than_background_images']}장뿐**이었다. 평균 거리값도 오류 영역 {diagnostic['mean_error_region_distance']:.5f}, 그 밖 {diagnostic['mean_other_region_distance']:.5f}로 오류 영역 쪽이 높았다. 따라서 ‘누락 영역을 모두 정상 배경처럼 보아서 실패했다’는 단순한 설명은 이번 측정이 지지하지 않는다.

대신 **가장 높은 점수가 실제 오류 밖에 생기는 문제**를 확인했다. 원래 거리값의 최댓값은 {ranking['distance_peak_outside_count']}/124장에서 오류 밖에 있었고, 학습한 판정층은 {ranking['head_peak_outside_count']}/124장으로 늘었다. 상위 10개 영역 중 실제 오류와 겹치는 비율도 거리값 대조군 평균 {100*ranking['mean_distance_top10_true_fraction']:.2f}%에서 학습층 {100*ranking['mean_head_top10_true_fraction']:.2f}%로 떨어졌다. 이 수치는 128px 마스크를 max-pool한 학습 해상도 32px 기준이며 원본 픽셀 IoU와 다르다.

즉 실제 오류 영역에 신호가 있어도 이미지 점수에 사용하는 최고점이 다른 영역에서 발생하고, 학습층이 새 작품군의 정확한 위치를 보존하지 못했다. 학습층이 작품별 외형 단서에 과적합했을 가능성과 위치 정확도 대신 이미지 AUC로 후보를 선택한 목적 차이는 추가 분리 실험이 필요한 가설이다. 이 진단으로 모델이나 임계값을 바꾸지는 않았다.

이번에는 시험 결과를 보고 임계값을 낮추거나 다시 학습하지 않았다. 다음 방법은 **정상 참조의 자세 정렬과 있어야 할 부품의 공간 관계 유지**를 함께 다뤄야 한다. 더 오래 반복 학습하는 것만으로 해결됐다고 주장하지 않는다. 작품 선정 전에도 기존 MAD 사진의 시점 대응/부품 존재 구조를 연구할 수 있으며, 새 합성 자료를 만들 경우 실제 오류 사진과 별도로 표시·평가해야 한다.

## 비교의 한계와 현재 선택

레고는 동일한 v3/v4 fit·개발·시험 목록과 정상 보정 사진을 유지했지만 전처리·모델·목적함수를 함께 바꿨다. 단일 요소만의 효과를 분리한 실험은 아니다. 평가 작품군의 fit 정상 지원 자료가 허용되고 다른 작품군의 오류를 학습하는 OOF다. 서로 다른 6개 모델의 합산이며 단일 배포 모델의 점수가 아니다. 기존에 살펴본 연구 평가셋이므로 새 독립 최종 시험으로 주장하지 않는다. 사진 수가 독립 실물 제작 회차 수인 것도 아니다.

종이접기의 새 가중치는 비교 후보로 남기고 기존 v2를 유지한다. 레고도 v3/v4와 새 후보를 모두 보존하며 자동 승인용으로 선택하지 않는다. 앱의 작품 선택·검사·수정·재검증, 3D/AR 완성 여부는 이 연구 수치와 구분한다. 신규 실제 오접기 모델이나 초기 작품을 임의로 확정하지 않았다.

## 실행과 저장물

프로젝트 루트에서 기존 프로젝트 전용 GPU 환경을 사용한다.

```powershell
# 현재 연구 후보의 실제 점수. 원본 사진을 별도로 준비
.\\.venv-gpu\\Scripts\\python.exe research\\recovery_v5\\predict.py lego .\\photo.jpg --category Bird
# 특징 벡터 계산만 가능하며 실제 오접기 판정은 unavailable
.\\.venv-gpu\\Scripts\\python.exe research\\recovery_v5\\predict.py origami .\\photo.jpg
# 저장 모델, 분할, 과거 파일, 개인정보 검사
.\\.venv-gpu\\Scripts\\python.exe research\\recovery_v5\\verify.py
```

`photo.jpg`는 입력 예시다. 레고 지원 연구 범주는 Bird/Elephant/Parrot/Pig/Scorpion/Unicorn이며 이를 임의의 실제 제품에 붙여 승인하지 않는다. 점수는 `source=model`이지만 `status=uncertain`, `can_advance=false`다. 종이접기는 `results/origami/encoder.pt`의 encoder state dict, 레고는 `results/lego/encoder.pt`의 고정 encoder와 작품군별 판정층/정상 특징 bank를 사용한다. 정상 bank는 공개 정상 사진에서 나온 특징 tensor이며 원본 사진이 아니다.

학습은 `train_origami.py`, `train_lego.py`다. 기존 결과가 있으면 덮어쓰기를 거부하며 새 실험은 별도 버전으로 만들어야 한다. 학습/전체 검증에는 기존 공개 원본 사진·마스크와 과거 split/가중치가 별도로 필요하다. 해당 파일들은 공개 ZIP에 넣지 않는다. 이번 GPU 작업은 종료했고 계속 돌아가는 작업은 남기지 않는다.

## 검증·개인정보·출처

`research/recovery_v5/verification.json`에 레고 154장 전체 점수/마스크, 정상 특징 bank 6개 재구성, 학습된 판정층 6개와 고정 encoder 보존, 종이접기 930장 예측 재현·layer4만 변경·model_id 분리·개발 기준 유지 검사를 기록했다. 실제 추론 함수도 레고 12건과 종이접기 특징 출력으로 확인했다. 과거 파일 해시가 유지됐으며 학습 시작 코드/프로토콜 해시도 보존했다. 검증 통과는 판정 성능이 충분하다는 뜻이 아니다.

개인정보 제출, 외부 학습/실험 추적 서비스, 사용자 사진·계정·개인 문서를 사용하지 않았다. 새 코드·결과·로그·가중치 메타데이터에서 알려진 로컬 계정·홈 경로·PC 식별자 검출은 0건이다. 원본 EXIF와 사용자 정보를 가중치에 기록하지 않는다. 알려지지 않은 모든 개인정보나 PC 전체를 검사했다는 의미는 아니다.

`python research/recovery_v5/release.py`는 허용 목록만 포함한 `dist/recovery-v5-release.zip`과 `dist/privacy-recovery-v5-report.json`을 만든다. 원본 사진·영상·환경·로그·자격증명·Git 이력은 제외하고 업로드하지 않는다. 연구 출처와 이용조건은 유지한다: [MAD-Real](https://github.com/EricLee0224/PAD) 데이터 CC BY-NC-SA 4.0, [종이접기 배포처](https://zenodo.org/records/20526453) 표기 CC BY 4.0(개별 원 사진 권리 독립 미검증), TorchVision BSD 고지. 공개 묶음이 상업 이용 권한까지 확인된 완제품이라는 뜻은 아니다.
'''
    (R.parent/'docs/recovery-v5.md').write_text(text,encoding='utf-8');print('Wrote completed recovery report')
if __name__=='__main__':main()
