"""Generate a measured Korean research report; do not infer application approval."""
from common import *
from model import auc

def table_row(name,r):return f"| {name} | {r['hits']}/{r['missing']} | {r['false_alarms']}/{r['normal']} | {r['macro_f1']:.4f} | {r['category_mean_auc']:.4f} |"

def main():
    out=ROOT/'results/lego';d=read(out/'comparison.json');v=read(R/'pose_v6/results/lego/comparison.json');old=v['rows']['aligned'];new=d['rows'];folds=read(out/'folds.json');verify=read(ROOT/'verification.json')
    med={str(label):float(np.median([r['score'] for r in old if r['label']==label])) for label in [0,1]};over={str(label):sum(r['score']>.95 for r in old if r['label']==label) for label in [0,1]}
    cats=[]
    for cat in sorted({r['category'] for r in new}):
        a=[r for r in old if r['category']==cat];b=[r for r in new if r['category']==cat]
        def m(rs):
            x=binary(torch.tensor([r['label'] for r in rs]),torch.tensor([r['raw_error'] for r in rs]));x['auc']=auc([r['label'] for r in rs],[r['score'] for r in rs]);return x
        cats.append({'category':cat,'v6':m(a),'v7':m(b)})
    dump(out/'diagnosis.json',{'v6_score_median_by_label':med,'v6_scores_above_point95_by_label':over,'per_category':cats,'causal_claim':'Evidence consistent with objective/aggregation mismatch; no separate causal attribution to each new feature. Not all categories improved.'})
    table='\n'.join([table_row('v3',d['previous']['v3']),table_row('v4',d['previous']['v4']),table_row('v5',d['previous']['v5']),table_row('직전 v6',d['previous']['v6']['full_raw']),table_row('이번 v7',d['current']['full_raw'])])
    cat_table='\n'.join(f"| {r['category']} | {r['v6']['hits']} → {r['v7']['hits']} / {r['v7']['missing']} | {r['v6']['false_alarms']} → {r['v7']['false_alarms']} / 5 | {r['v6']['auc']:.3f} → {r['v7']['auc']:.3f} |" for r in cats)
    subset=d['current']['aligned_subset_raw'];prev=d['previous']['v6']['aligned_subset_raw']
    text=f'''# 레고 사진 전체 누락 판정 GPU 학습 v7

2026-11-28. **직전 v6보다 사진 단위 누락 판정이 개선됐다. 동일154장 연구 비교에서 검출11→22/124, 정상 오경보2→3/30, 작품군 평균 AUROC0.411→0.679이다. 오류 위치 IoU0.1299는 유지했다.** 누락102/124건을 놓치므로 실제 조립 승인·수정 완료 판정 모델은 아니다. v3의 검출37건과 Macro-F1에는 여전히 미달한다. 작품은 미정이며 기존 모델·서버·Unity·APK·종이접기는 교체하지 않았다.

## 성능 하락의 원인과 근거

1. v6는 픽셀별 BCE/Dice로 위치를 학습했지만 사진 판정은 48×48 맵의 높은23개 값(약1%) 평균이었다. 사진 전체 정상/누락을 직접 학습하는 손실이 없었다. 위치가 좁혀져도 소수의 높은 정상 잔차가 사진 점수를 지배할 수 있다.
2. 실제 v6 시험 점수 중앙값은 정상 **{med['0']:.4f}**, 누락 **{med['1']:.4f}**였다. 정상30장 중 {over['0']}장, 누락124장 중 {over['1']}장이0.95를 넘었다. 이는 확률 보정된 누락 가능성이 아니다. 정상 calibration95백분위가0.948~0.991까지 올라갔고 실제 누락도 이를 넘기 어려웠다. 단순히 임계값만 내려 해결됐다고 볼 수 없는 AUC 저하가 함께 있었다.
3. 2D 정렬은 3D 깊이·가림·시점 차이를 없애지 못한다. 한 지역의 높은 점수만으로 실제 누락과 남은 정렬 차이를 구분하기 어렵다. 위 통계는 집계 방식/학습 목적 불일치와 일치하는 증거이며 각각의 원인을 독립적으로 확정하는 인과 실험은 아니다.

## 구현·학습한 것

v6의 특징 추출기와 최종 오류 위치 모델은 바이트 단위로 보존했다. 사진 전체 판정은 별도 이진 신경망이 담당한다. 전체 유효 영역, 정상 참조의 특징점 convex hull 안/밖에서 평균·분산·상위값·높은 점수 영역의 면적·연결 성분 크기를 계산한다. 같은 위치 모델로 정렬 전/후 점수를 얻고 정렬 성공·inlier·겹침·잔차, 고정 특징의 차이도 함께 사용한다. 정상 참조의 hull은 대략적인 물체 지원 영역이며 실제 부품 분할 정답이 아니다.

같은 범주의 정상 calibration10장을 기준으로 중앙값/IQR 차이를 추가한다. calibration 사진 자신의 점수를 구할 때는 자신을 제외한9장으로 정규화한다. 원래 입력과 정상 대비 특징을 함께 넣어 linear 또는16unit MLP가 사진 단위 정상/누락 BCE를 학습한다. 이미지 점수는 여전히 보정된 확률이 아니다. 여기서 사진 전체 판정은 **사진당 한 개의 판정**을 뜻하며 전처리는 기존 중앙80% crop이므로 원본 사진의 모든 가장자리를 검사하지는 않는다.

**학습 결과를 다시 학습 입력으로 쓸 때의 누출을 막기 위해 중첩 교차 학습을 했다.** 바깥 시험 작품군과 개발 작품군을 제외한4개 작품군 각각에 대해, 그 작품군의 오류/시험 사진을 보지 않은 위치 모델로 판정층 입력을 만들었다. 기존 다른 v6 fold 모델을 무작정 재사용하면 현재 시험 작품군 오류가 그 모델 학습에 들어갈 수 있어 새 내부 모델24개를 만들었다. 정상 지원 fit246장은 이전 프로토콜과 같이 허용한다.

- 자료: 기존 공개 MAD-Real460장(정상 fit246, calibration60, test154; 실제 누락124장). 새 다운로드·합성 오류·사용자 사진은 추가하지 않았다.
- 내부 위치 모델:24개×6epoch, 고정 ImageNet 특징 위의 공간 decoder를 GPU 학습. outer held/dev 오류 사진은 모두 제외, 선택 없이6epoch 고정.
- 사진 판정층:6fold×2후보×300epoch, GPU full batch; 클래스·작품군 균형 BCE와 정규화. 매25epoch 개발 AUC 최대, 동률 개발 BCE 최소로 선택한다. 시험 사진 점수는 선택 기록 저장 후 계산했다.
- 각 fold의 학습 작품군 calibration40장을 추가 정상 판정 학습 예로 사용했다. 기존 사진의 용도를 늘린 것이며 새 사진40장을 확보했다는 의미가 아니다. held/dev calibration은 gradient 학습에 넣지 않았다.
- 임계값: held 정상 calibration10장 점수의95백분위. 소표본이므로 실제 오경보5%를 보장하지 않는다. 시험 결과를 보고 임계값을 재조정하지 않았다.

학습 실행 시간은 **{d['seconds']:.1f}초**였다. 이미 계산된 약2GB의 고정 비전 특징 cache를 재사용하고 작은 decoder/판정층만 학습해 빠르다. 대형 비전 모델 전체를 처음부터 학습한 것이 아니다. 내부 decoder24개와 선택된 판정층6개의 CUDA gradient 및 가중치 변경을 기록했다. ImageNet encoder와 배포용 위치 모델은 고정이다. Torch{verify['torch']}, NumPy{verify['numpy']}, OpenCV4.12, 기존 프로젝트 GPU 환경을 사용했다.

## 동일 자료 비교

전체154장의 연구용 원시 점수 비교다. 정렬 실패23장도 identity 변환으로 계산한 값이 들어 있다. 운영에서는 이23장을 판단하지 않고 재촬영으로 보류한다.

| 모델 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품군 평균 AUROC |
|---|---:|---:|---:|---:|
{table}

정렬 성공131장(누락108·정상23)만 비교하면 **누락 {prev['hits']}→{subset['hits']}/108, 오경보 {prev['false_alarms']}→{subset['false_alarms']}/23**, Macro-F1 {prev['macro_f1']:.4f}→{subset['macro_f1']:.4f}, 평균AUROC {prev['category_mean_auc']:.4f}→{subset['category_mean_auc']:.4f}다. 실패23장(누락16·정상7)은 두 버전 모두 기본 추론에서 `score=null`, `status=needs_retake`다.

| 작품군 | 누락 검출 v6→v7 | 정상 오경보 v6→v7 | AUROC v6→v7 |
|---|---:|---:|---:|
{cat_table}

모든 작품군이 개선된 것은 아니다. 위치 맵을 바꾸지 않아 실제 누락124장의 평균IoU **{d['current']['mean_missing_iou']:.4f}**, coarseAP **{d['current']['mean_missing_coarse_ap']:.4f}**는 동일하다. 저장 가중치와 실제 마스크 계산으로 유지 여부를 검증했다. 개선된 합산 AUC를 정확도67.9%라고 부르지 않는다.

## 한계와 다음 자료

이 결과는 같은 공개 평가셋을 여러 회차 재사용한6개 모델의 교차검증 합산이다. 독립 실물 제작 회차 시험도, 새로운 임의 작품의 무지원 판정 성능도 아니다. held 작품군의 정상 fit/calibration 지원이 있으며, 내부6epoch 위치 모델과 외부에서 선택된 v6 위치 모델 사이에 분포 차이가 남는다. 정상 사진 수가 적고 가림·시점 및 반복 부품 차이가 있어 여전히 많은 누락을 놓친다. 이번 묶음 개선의 각 특징별 독립 기여도는 측정하지 않았다.

작품 선정 전 다음 자료는 **새 공개 모델/새 촬영 회차의 정상과 실제 부품 제거 사진 쌍**, 정상 시점 변화, 가림만 있고 누락은 없는 어려운 정상 예가 유용하다. 같은 물체의 다른 시점 사진을 독립 시험으로만 늘리지 말고 조립 회차/작품 단위로 분리해야 한다. 기준 정상→부품1개 제거→복구 후 정상 묶음, 제거 부품ID/위치 마스크/가려짐/시점을 함께 기록한다. 기존 [직접 촬영표](target-error-capture.md)를 사용할 수 있다. 현재 지원이 없는 종이접기 오접기 성능으로 이 결과를 확대하지 않는다.

## 실행·검증

프로젝트 루트에서 실행한다. 현재 PC는 pose_v6의 프로젝트 전용 OpenCV/NumPy를 재사용한다. 새 환경 또는 ZIP에서는 GPU PyTorch 환경을 마련하고 아래 의존성을 새 프로젝트 폴더 안에만 설치한다.

```powershell
# 새 환경에서만 필요; 기존 전역 환경은 바꾸지 않음
.\\.venv-gpu\\Scripts\\python.exe -m pip install --no-deps --target research/image_v7/.deps -r research/image_v7/requirements-pose.txt
# photo.jpg와 normal.jpg는 직접 지정할 입력 예시
.\\.venv-gpu\\Scripts\\python.exe research/image_v7/run.py predict photo.jpg --reference normal.jpg --category Bird
# 원본 공개 자료와 기존 v6 특징 cache가 있는 전체 프로젝트에서 재현 검사
.\\.venv-gpu\\Scripts\\python.exe research/image_v7/run.py verify
```

연구 범주는 Bird/Elephant/Parrot/Pig/Scorpion/Unicorn이다. 정상 참조는 같은 작품·상태·가까운 시점이어야 한다. 원실험은 후보8장 중 정상 참조를 선택했고 CLI는 지정한 참조를 사용한다. 다른 참조에서는 점수가 달라진다. 새로운 작품에 범주 이름만 붙여 사용하는 것은 검증된 적용이 아니다. 정상 보정 자료도 새로 준비해야 한다.

성공해도 `source=model`, `status=uncertain`, `can_advance=false`, `approved_regions=[]`다. `--research-fallback`은 정렬 실패 비교용이며 승인 기능이 아니다. `run.py train`은 기존 결과 덮어쓰기를 거부하며 새 실험은 별도 버전에서 진행한다. 학습에는 기존 MAD 원본/마스크, v6cache·체크포인트·분할 기록이 별도로 필요하다.

검증 결과: 저장 판정154건 재계산, 실제 누락마스크124건 IoU 재계산, 내부 분할24개와 pixel hash 누출 검사, 실제 정상/누락 CLI12건, 정렬 실패23건 보류, 과거 체크포인트/ZIP 보존을 통과했다. `research/image_v7/verification.json`, `results/lego/comparison.json`, `diagnosis.json`, `inner-folds.json`, `selection-*.json`에 근거를 기록했다.

## 개인정보와 보관

외부 학습/추적·개인정보 제출·업로드 없이 프로젝트 안에서 학습했다. 사용자 개인 사진·문서·계정은 학습에 넣지 않았다. 데이터셋 상대 경로와 숫자 특징만 기록하고 EXIF·사용자명·PC명·개인 홈 경로를 모델 메타데이터에 저장하지 않았다. 알려진 로컬 식별자 검출0건이며 알 수 없는 모든 식별자에 대한 절대 보증은 아니다.

`run.py release`로 `dist/image-v7-release.zip`을 만든다. 새 코드·모델·수치·분할기록·문서·라이선스를 명시한 목록만 포함한다. 원본 사진/영상·로그·약2GB특징 cache·가상환경·의존성 폴더·자격증명·Git 이력은 제외한다. 숫자 집계 특징은 재현용으로 포함한다. 외부 업로드는 하지 않았다. 전체 프로젝트를 그대로 공개 가능한 것으로 간주하지 않는다.

공개 데이터 출처는 [MAD-Real 공식 저장소](https://github.com/EricLee0224/PAD), 데이터 이용조건은CC BY-NC-SA4.0이다. 교차 예측으로 최종 판정기를 학습하는 원칙은 [scikit-learn StackingClassifier 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)의 동일 자료 학습시 과적합 설명을 참고했다. 실제 구현은 scikit-learn 학습기가 아닌 별도 PyTorch 코드다. TorchVision/OpenCV 고지를 함께 보관한다.
'''
    (R.parent/'docs/image-v7.md').write_text(text,encoding='utf-8')
    print('report written',flush=True)
if __name__=='__main__':main()
