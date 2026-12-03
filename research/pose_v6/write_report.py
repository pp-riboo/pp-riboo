"""Report aligned-control comparisons and abstentions, without claiming 3D part identity."""
from common import *
from geometry import cv2

def main():
    report=read(ROOT/'results/lego/comparison.json');verification=read(ROOT/'verification.json');assert verification['all_checks_passed']
    aligned=report['arms']['aligned'];control=report['arms']['unaligned_same_reference'];coverage=report['alignment'];previous=report['previous']
    comparison_rows='\n'.join(f"| {label} | {r['hits']}/{r['missing']} | {r['false_alarms']}/{r['normal']} | {r['macro_f1']:.4f} | {r['category_mean_auc']:.4f} |" for label,r in [('이전 v3',previous['v3']),('이전 v4',previous['v4']),('직전 v5',previous['v5']),('이번 정렬 없는 동일 참조 대조군',control['full_raw']),('이번 2D 정렬 적용',aligned['full_raw'])])
    subset=aligned['aligned_subset_raw'];failed=coverage['evaluation_images']-coverage['evaluation_accepted']
    dump(ROOT/'runtime.json',{'training':{'torch':'2.6.0+cu124','numpy':'2.5.4','opencv':'4.12.0','note':'Existing GPU NumPy preserved during training; separately verified compatible runtime below.'},'verified_inference':{'torch':torch.__version__,'numpy':np.__version__,'opencv':cv2.__version__},'dependency_location':'research/pose_v6/.deps','original_environment_modified':False,'known_local_identity_fields':False})
    dump(ROOT/'source-notes.json',{'date':'2026-11-28','new_error_photos_downloaded':0,'personal_information_submitted':False,'external_training_or_tracking':False,'sources':[{'name':'MAD-Real','url':'https://github.com/EricLee0224/PAD','license':'CC BY-NC-SA 4.0 dataset','use':'existing 460 real photos,124 real missing masks, same six category folds'},{'name':'OpenCV feature matching and RANSAC','url':'https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html','use':'SIFT ratio and robust matching concepts; our transform is constrained affine rather than full homography'},{'name':'OpenCV package','url':'https://pypi.org/project/opencv-python-headless/','use':'project-local CPU registration, 4.12.0.88; licenses included'},{'name':'TorchVision ResNet18','url':'https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html','use':'existing ImageNet initialization; frozen encoder; original BSD notice retained'}]})
    text=f'''# 레고 2D 자세 정렬·위치 관계 GPU 학습 v6

2026-11-28. **정상 사진을 2D로 정렬한 뒤 같은 위치와 이웃 영역 배치 차이를 비교하는 모델을 구현하고 GPU 학습했다. 오류 위치 추정은 개선됐으나 사진 단위 누락 검출은 악화돼 자동 승인 모델로 채택하지 않는다.** 작품은 정하지 않았고 기존 공개 MAD-Real 자료를 사용했다. 원본 작품 가이드·서버·Unity·APK·종이접기 모델은 교체하지 않았다.

## 구현한 정렬과 공간 비교

검사 사진마다 같은 연구 범주의 fit 정상 사진 중 ImageNet 전역 특징이 가까운 8장을 후보로 고른다. 자기 사진을 정상 참조로 선택하지 않는다. 중앙 80% 영역을 384px로 만들고 SIFT 특징을 추출한다. 중앙의 유색/어두운 영역을 우선 사용하고 특징이 부족하면 중앙 영역으로 완화한다. ratio test와 RANSAC으로 정상→검사 사진의 affine 변환을 추정한다. 최소 매칭·inlier 수/비율, 특징 분포 면적, 확대/축소·왜곡·겹침 비율을 검사한다.

이것은 **2D 근사 정렬이며 실제 3D 자세 추정이 아니다.** 공개 자료에는 부품 ID·연결 그래프 정답이 없어, 개별 부품 번호를 식별하는 모델도 아니다. 정렬 후 같은 위치의 ResNet18 layer1/2/3 특징 차이, 각 영역의 상하좌우 이웃 관계 변화, RGB/에지 차이, 유효 겹침 영역을 입력으로 사용한다. 1×1 채널 결합과 3×3 공간 문맥 convolution이 근처 영역의 구조 차이를 학습한다. 이웃 영역 관계는 부품 배치의 시각적 근사이며 정답 부품 그래프라고 표시하지 않는다.

정렬은 CPU OpenCV, 오류 공간 비교층은 GPU 학습이다. ImageNet 특징 추출기는 고정했고 오류 비교층의 실제 가중치·gradient 변경을 확인했다. 시점 변화로 가려진 면이나 깊이 차이는 2D 변환만으로 복원하지 못한다. fit 정상 사진 세 쌍을 직접 렌더링해 확인했으며 전체 위치/회전은 가까워져도 입체 부품의 일부 차이는 남았다. 검사용 그림은 `research/pose_v6/cache/alignment-preview.png`에 있으며 원본 미디어를 포함하므로 공개 ZIP에서는 제외했다.

## 학습과 비교 설계

기존 사진 460장과 실제 누락 마스크 124개를 사용했다. v3/v4/v5와 같은 6개 fold의 fit·개발·시험 사진 목록을 유지했다. 평가 작품군의 fit 정상 지원 사진과 별도 정상 calibration 10장은 허용하지만 해당 작품군 test 사진·마스크는 그 모델의 학습/개발에 넣지 않았다.

정렬 적용/정렬 미적용 두 실험군은 **같은 정상 참조 사진**을 쓴다. 따라서 참조가 달라서 생기는 차이를 줄였다. 두 실험군 각각 6개 모델 ×30 epoch, 총12개 모델·360 epoch를 실행했다. batch는 실제 누락4장+정상4장, 전경/배경 평균 BCE와 양성 Dice 손실을 사용했다. 매3epoch마다 개발 이미지 AUC와 오류 영역 coarse AP의 평균으로 checkpoint를 선택했다. 사진 점수는 예측 맵 상위1% 평균이고 기준값은 같은 정상 calibration 10장의95백분위다. 시험을 본 뒤 임계값·정렬 기준·모델을 다시 조정하지 않았다.

## 정렬 품질과 실패 처리

- 알려진 회전·이동을 fit 정상 사진 한 장에 적용한 단위 검사에서 변환 평균 오차 약0.042px, 빈 사진 거부를 확인했다. 이는 합성 카메라 변화 검사이며 오류 학습 사진을 만든 것이 아니다.
- 전체 {coverage['all_images']}장 중 {coverage['accepted']}장, 평가 {coverage['evaluation_images']}장 중 **{coverage['evaluation_accepted']}장**이 정렬 품질 기준을 통과했다. 이 비율을 실제 자세 정확도로 부르지 않는다.
- 통과한 매칭점의 중앙값 잔차는 {coverage['median_matched_error_before_px']:.2f}px→{coverage['median_matched_error_after_px']:.2f}px였다. 변환 추정에 사용한 점의 내부 잔차이므로 독립적인 3D 자세 정답 오차가 아니다.
- 평가에서 정렬에 실패한 **{failed}장(실제 누락16장·정상7장)**은 기본 추론에서 `source=unavailable`, `status=needs_retake`, `score=null`, `can_advance=false`다. 정렬 실패를 정상 조립으로 처리하지 않는다.

## 이전 모델과 동일 사진 비교

아래는 전체154장의 **연구용 원시 점수 비교**다. 정렬 실패 사진에도 비교 목적상 identity 변환으로 점수를 계산했다. 따라서 이 표를 실제 운영에서 자동 판단한154장이라고 해석하면 안 된다. 실패 사진을 제외한 좋은 결과만 발표하지 않기 위해 전체와 통과 부분집합을 모두 기록한다.

| 동일154장 | 누락 검출 | 정상 오경보 | Macro-F1 | 작품군 평균 AUC |
|---|---:|---:|---:|---:|
{comparison_rows}

정렬 통과131장만 보면 정렬 모델은 실제 누락 **{subset['hits']}/{subset['missing']}건**, 정상 오경보 **{subset['false_alarms']}/{subset['normal']}건**이다. 나머지23장은 보류다. 검출 성능이 충분하지 않아 실제 다음 단계 승인에 연결하지 않는다.

| 실제 누락124장의 위치 지표 | 값 |
|---|---:|
| 직전 v5 평균 IoU, 기준확률0.5 | 0.0203 |
| 이번 같은 참조·정렬 없음 평균 IoU | {control['mean_missing_iou']:.4f} |
| 이번 2D 정렬 적용 평균 IoU | **{aligned['mean_missing_iou']:.4f}** |
| 같은 참조·정렬 없음 coarse AP | {control['mean_missing_coarse_ap']:.4f} |
| 2D 정렬 적용 coarse AP | **{aligned['mean_missing_coarse_ap']:.4f}** |

IoU는 정답 오류 영역과의 겹침이며 분류 정확도가 아니다. 48px crop 예측을 전체96px 맵으로 돌려 고정0.5 기준으로 비교했다. coarse AP는 crop 마스크를192px→48px max-pool한 별도 학습 해상도 지표라 원본 픽셀 정확도로 부르지 않는다. 두 위치 지표는 정렬 실패의 연구 fallback도 포함한다.

**정렬과 이웃 구조 비교는 이번 실험에서 오류 위치를 좁히는 데 도움이 됐다. 하지만 전체 사진의 오류 유무를 구분하는 AUC/검출률은 개선되지 않았다.** 정상 사진의 시점/깊이 차이도 높은 지역 점수를 만들 수 있고, 상위1% 점수만으로 사진 전체를 판단하는 규칙이 위치 추정의 개선을 활용하지 못했을 가능성이 있다. 각각의 인과 효과를 분리해 확정한 것은 아니다. AUC 자체도 낮으므로 임계값만 낮추는 것이 검증된 해결책이라고 주장하지 않는다.

다음 연구는 정상 사진의 높은 잔차와 실제 누락 영역을 구분하는 사진 단위 집계, 정렬 불확실성, 깊이·가림을 고려한 대응이 필요하다. 같은 공개 자료로 연구할 수 있지만 평가셋을 반복해서 보고 개선한 수치는 독립 검증으로 취급하지 않아야 한다.

## 실행 방법

이 PC의 기존 GPU 환경은 변경하지 않고 추가 라이브러리는 `research/pose_v6/.deps`에 설치했다. 학습은 기존 NumPy2.5.4 환경에서 실행했고, OpenCV4.12가 선언한 호환 범위에 맞춘 NumPy2.2.6을 별도 폴더에 추가한 뒤 **전체 결과를 다시 재현 검증**했다. `run.py`가 프로젝트 전용 의존성을 먼저 읽는다. 전역 Python이나 다른 프로젝트의 NumPy는 바꾸지 않았다.

```powershell
# 이미 이 PC에는 준비됨. 새 환경에서는 프로젝트 전용 경로에만 추가
.\\.venv-gpu\\Scripts\\python.exe -m pip install --no-deps --target research/pose_v6/.deps -r research/pose_v6/requirements-pose.txt
# photo.jpg와 normal.jpg는 별도로 준비할 입력 예시
.\\.venv-gpu\\Scripts\\python.exe research/pose_v6/run.py predict photo.jpg --reference normal.jpg --category Bird
# 저장 모델·정렬·실패 보류·개인정보 검사
.\\.venv-gpu\\Scripts\\python.exe research/pose_v6/run.py verify
```

정상 참조는 같은 단계·가까운 시점이어야 한다. 연구 범주는 Bird/Elephant/Parrot/Pig/Scorpion/Unicorn이며 실제 시연 작품을 확정한 것이 아니다. 전체 원본 프로젝트의 학습은 자동으로 후보8장 중 참조를 골랐고, CLI는 사용자가 제공한 참조로 정렬하므로 다른 참조를 주면 점수도 달라진다. 공개 ZIP에 원본 정상 사진을 포함하지 않는다.

정렬에 성공해 실제 모델 점수가 나와도 `status=uncertain`, `can_advance=false`, `approved_regions=[]`다. 기본값은 정렬 실패 시 점수를 반환하지 않는다. `--research-fallback`은 실패 사진의 identity 변환 점수를 연구 비교용으로 출력하는 명시적 옵션이며 승인 기능이 아니다. `--arm unaligned_same_reference`로 정렬 없는 대조 모델을 실행할 수 있다.

학습 명령은 `run.py train`이며 기존 결과가 있으면 덮어쓰기를 거부한다. 재학습/전체 검증에는 별도 확보한 MAD 원본 사진·마스크와 과거 fold/가중치가 필요하다. 새 실험은 별도 버전에서 진행한다. 이 회차는 종료했고 백그라운드 학습은 남기지 않는다.

## 검증·보관·개인정보

`research/pose_v6/verification.json`에서 두 실험군의154장씩 **308건** 점수·마스크 재현(최대 점수차 {verification['max_score_delta']:.8f}), 정렬154건 재계산, GPU 학습 decoder12개, 고정 encoder 보존, 같은 참조 대조, 실제 추론24건, 정렬 실패 재촬영23건, 과거 파일 해시 보존을 확인했다. 정렬 성공 여부·참조 선택·실패 이유는 `results/lego/alignments.json`, 전체 비교는 `results/lego/comparison.json`에 있다.

개인정보 제출·외부 학습/추적·사용자 사진/개인 문서 사용·외부 업로드는 없었다. 학습/결과에는 데이터셋 상대 경로만 쓰며 EXIF·계정·PC 식별자는 가중치에 기록하지 않는다. 알려진 로컬 식별자 검출은0건이다. 이 검사가 알려지지 않은 모든 개인정보나 PC 전체를 보증하는 것은 아니다.

`run.py release`로 로컬 `dist/pose-v6-release.zip`을 만든다. 새 코드·가중치·비교 수치·실행 문서·라이선스만 포함하며 원본 사진·검사용 그림·특징 cache·로그·가상환경·`.deps`·자격증명·Git 이력은 제외한다. 개인정보 및 파일별 해시는 `dist/privacy-pose-v6-report.json`에 기록한다. 원본 프로젝트 폴더 전체가 공개 가능하다고 표시하지 않는다.

공개 자료는 [MAD-Real](https://github.com/EricLee0224/PAD), 데이터 CC BY-NC-SA4.0이다. [OpenCV 매칭/RANSAC 설명](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html)을 참고한 별도 affine 구현이며 공식 homography 예제를 그대로 재현한 것은 아니다. TorchVision BSD와 OpenCV/제3자 고지는 함께 보관한다. 자료 이용조건은 원본을 ZIP에서 제외해도 유지된다.

평가는 기존에 사용한 연구 benchmark를 재사용했고 서로 다른6개 모델의 OOF 합산이다. 평가 작품군의 fit 정상 사진이 지원 자료로 들어가며 새 작품의 무지원 성능이 아니다. 사진 수가 독립 실물 제작 횟수인 것도 아니다. 위치 지표 향상을 실제 조립 수정 안내의 완성이나 Android/AR 실기기 검증으로 확대하지 않는다.
'''
    (R.parent/'docs/pose-v6.md').write_text(text,encoding='utf-8');print('Wrote completed alignment report')
if __name__=='__main__':main()
