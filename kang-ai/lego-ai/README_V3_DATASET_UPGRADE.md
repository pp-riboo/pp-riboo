# V3.1 판정 AI 데이터셋 생성 패치

기존 Phase 3 설치 및 Pilot geometry PASS가 전제다. 신규 파일만 추가한다. 이전 `pilot_v3`, 3D 모델, 기존 렌더러, Pose Probe는 변경하지 않는다. Python NumPy/Pillow와 기존 BlenderProc/Blender 4.2.1을 이용한다.

## 실행

```bash
cd ~/Desktop/P_project/lego-ai
unzip -n ~/Downloads/lego_v3_dataset_upgrade.zip
python3 -m unittest discover -s tests -p 'test_v3_dataset_upgrade.py' -v
python3 scripts/build_render_v31.py --dry-run
python3 scripts/build_render_v31.py --assembly 31066/rover --step 5 --run-id pilot_v31
python3 scripts/build_render_v31.py --run-id pilot_v31
```

Smoke는 20장(오류 3개가 모두 있으면). Pilot은 기존 geometry 27개가 유지된 경우 180장/108 error pairs. Smoke는 네 각도 범위를 모두 검증하기 위해 기존 계획의 4 views 사용. 같은 run-id로 전체 Pilot을 실행하면 완료된 Rover 5단계 배치를 SHA-256 검사 후 재사용한다. 재실행은 같은 옵션/같은 run-id를 사용한다. 다른 해상도나 뷰 수에는 새 run-id를 쓴다. 실패 시 해당 로그와 recovery job을 확인한다. `--dry-run`은 geometry 검사 및 수량 예측만 하며 렌더 검증은 아니다.

## 설계

- Reference와 Normal/Error Query는 동일한 정상 조립 단계와 동일한 K를 사용한다. Normal/Error Query의 카메라, 조명, 바닥, 후처리 seed는 동일하다. Reference는 별도 환경과 0 / 2–10 / 10–20 / 20–30도 오프셋을 순환한다. 4개 뷰의 각도 분포는 각 구간 1개씩, 8개는 각 2개씩. 카메라 광축과 전체 회전 행렬의 상대각 모두 30도 이하를 검사한다. 0–2도 사이의 비영점 오프셋은 현재 없다. `view_id`가 같아도 카메라 행렬이 다를 수 있다. Reference와 Query의 `annotation.json` 카메라를 개별 사용한다. 기존 V3 matching 진단은 같은 view ID를 같은 자세로 취급하므로 새 데이터에 그대로 사용하지 않는다.
- 정상 형상 기준 azimuth sector마다 3개 후보에서 32x32 coarse raycast 가시성(이미 관측한 부품은 가중치 감소)을 평가. 정답 오류 부품과 오류 모델을 카메라 선택에 사용하지 않는다. coarse raycast는 근사이며 실제 작은 부품 가시성을 보장하지 않는다. 두 카메라 모두 normal mesh bound box가 5.5% margin 내에 있도록 거리 설정 후 2–14% 여유를 더한다. 오류 모델은 별도 프레이밍하지 않는다. 오류가 잘릴 수 있으므로 mask 품질 검사를 유지한다.
- 절차적 바닥 질감, 6가지 바닥색 계열, roughness, 조명 크기/색/세기/위치, 거리, exposure, white balance, noise, 약한 blur를 다양화한다. 실제 사진, 주변 물체, 손 가림 또는 렌즈 왜곡은 포함하지 않는다. RGB에는 비기하학적 후처리만 적용. 원본은 `rgb_clean.png`, 학습 입력은 `rgb.png`. 양쪽 Query에 같은 seed를 쓰므로 후처리 노이즈 차이가 오류 자체의 차이로 학습되지 않도록 한다. RGB 변화량은 clean RGB에서 계산한다.
- 512 기준 100 pixel 및 MAE>=2 유지. 해상도를 바꾸면 픽셀 기준은 면적에 비례해 스케일링. `usable_candidate`: 누락은 expected 보임, 위치/방향은 양쪽 보임, 변화량 충분. `partial_evidence`: 위치/방향 한쪽만 보이며 변화량 충분. `review_visibility`: 양쪽 작은/가려진 경우 또는 변화량 부족. partial은 4종 분류 정답에서 제외하고 별도 보관; review는 판단보류 후보이지 자동으로 정상 또는 재촬영 정답이 아니다. 물리적 유효성은 이전 candidate 검사 결과를 유지하며 실제 조립 검증은 아니다.
- `--resolution 768` 또는 `1024` 지원. 기본 512를 유지한다. 높은 해상도를 사용하면 학습 시 입력 해상도도 고려해야 한다. 부분 확대 crop과 실제 사진 기반 환경 검증은 아직 미포함.

## 출력

`dataset/v3_render/pilot_v31/`에 생성. 이전 데이터와 분리. 배치 완료 시 원본 geometry 및 출력 hash 검증, 오류 발생시 recovery. 새 run 계약은 plan hash, 해상도, dataset version을 기록한다.

- `reports/render_*.json`: 품질 유형별 통계, 최대 각도, 실제 정상 모델 화면 점유율, 4종 샘플 수, full/evidence 없는 상태.
- `manifests/pairs_*.json`: 모든 오류 Pair, 품질/각도/Mask 경로.
- `manifests/judgement_samples_*.json`: 정상 Query는 view마다 1회만, 오류는 full evidence 후보만. 정상 샘플에 오류별 중복 가중치를 주지 않는다.
- `manifests/partial_evidence_*.json`: 부분 증거 후보.
- `manifests/abstain_candidates_*.json`: 검토 대상.
- 모든 경로는 run root에 상대적. manifest는 train/validation/test 분리 전 자료다. 제품 단위 분리를 먼저 적용하고 학습한다. Pilot 단계 데이터로 최종 성능을 주장하지 않는다. 정상 및 오류 Query의 depth/mask는 학습 정답이나 평가용이며 실제 판정 입력으로 가정하지 않는다.

전체 데이터 생성 전 Pilot에서 이미지 수, 각도 최대값, 4종 샘플 수, 유형별 품질, 가시성 없는 상태, 실제 RGB 예시를 확인할 것. 대형 모델 검증 및 제품별 split은 별도 단계.

## 검증

컨테이너에서 기존 Phase3 render_common을 사용해 8개 단위 테스트 통과: 960 view pair의 framing/각도/회전, seed 및 prefix 재현성, 가시성 후보 선택, RGB 후처리, 품질 분기, pair mask/clean RGB, role별 카메라 검증, 저장 계약. Python 문법 검사. Blender/BlenderProc 실행 및 실제 Mac 렌더링 성능은 미검증.
