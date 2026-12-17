# V3.1 판정 AI Pilot

기존 렌더링/geometry/학습 파일은 수정하지 않는다. 기본 경로 `dataset/v3_render/pilot_v31`에서 9개 stage와 180장 렌더링이 완료된 manifest/report 쌍을 선택한다. Smoke manifest는 제외한다. 완전한 manifest가 여러 개라면 `--manifest`로 지정한다. 현재 사용자 보고 기준 normal 36, missing 25, wrong_position 12, wrong_rotation 26 (99 samples); 36 reference images (총 135 unique RGB expected).

GPU 서버에서 실행:

```bash
cd ~/lego-ai
source scripts/setup_gpu.sh
export USE_TF=0 USE_TORCH=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python3 -m unittest discover -s tests -p test_v31_pilot.py -v
python3 training/train_v31_pilot.py --batch-size 8
```

기존 DINOv3 cache의 정확한 revision을 local_files_only로 읽는다. GPU는 visible device 하나만 허용한다. 기존 데이터셋의 절대 경로를 입력으로 쓰지 않는다. 모델을 고정하고 512 RGB에서 CLS 및 32x32 patch embedding을 추출한다. 두 분류 head는 class-balanced ridge regression으로 학습하고, train-fold-only centering 및 block scaling과 고정 alpha=1을 사용한다. Query-only는 CLS/mean patch, reference-aware는 같은 query feature + CLS/patch residual 및 direct/local patch score summary를 쓴다. 별도 위치 head는 direct/local residual 3개로 weighted ridge를 학습한다. Mask는 train target 또는 held-out evaluation에만 쓰인다. Query의 depth/instance, 오류 부품 좌표, 제품 ID 및 label은 추론 feature에 들어가지 않는다.

3회 product-held-out 평가를 수행한다. 모델 선택이나 threshold 최적화는 하지 않는다. `pooled_out_of_fold`에 accuracy, Macro F1, false normal, false error, confusion matrix; `folds`에 제품별 성능; `localization_full_grid`에 full-grid patch AUC, threshold .5 IoU, normal alarm (one or more positive patches) 기록. Ridge score는 보정된 확률이 아니다. 결과 경로 `results/v31_pilot/report.json`. 4개 클래스에 대해 평가 제품에 실제 표본이 없는 경우 class F1 null, 해당 fold Macro F1은 표본이 있는 클래스만 사용한다. Pooled Macro F1은 4개 모두 평가한다. 독립적인 최종 test나 V2와 직접 비교할 공통 benchmark가 아니다. 부분 증거 및 판단 보류 후보는 기본 학습 제외. 현재는 판정 학습 구조의 feasibility만 평가하며 모델 checkpoint, stage recognition, pose estimation, real-photo accuracy는 범위 밖이다.

검증: Python compile, numpy 합성 분류/위치 head, 3-fold 및 누출 검증 단위 테스트. 실제 GPU inference/실제 V3.1 이미지 미검증.
