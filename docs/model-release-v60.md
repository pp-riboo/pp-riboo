# v60 모델 포함 배포와 실사진 검증

이 버전은 학습된 가중치까지 제공하는 **실험용 배포**입니다. 실행 성공과 정상·오류 판정 성공은 다릅니다. 정상 승인이나 개별 부품 수정 안내에 사용할 정확도는 확보하지 못했습니다.

## 설치

[모델 Release](https://github.com/pp-riboo/pp-riboo/releases/tag/truck-real-v60-experimental)에서 ZIP을 받거나 프로젝트 루트에서 설치 도구를 실행합니다.

```powershell
python scripts/install-truck-real-model.py
# 이미 ZIP을 받은 경우:
python scripts/install-truck-real-model.py --archive "truck-real-v60-experimental.zip"
python -m pip install -r models/truck-real-v60/requirements.txt
python models/truck-real-v60/infer.py self-test --device cpu
python models/truck-real-v60/infer.py assist --image "photo.jpg" --output result.json
```

서버의 사진 분석 실행 환경은 `.venv-gpu` 또는 `PHOTO_PYTHON` 환경변수로 지정합니다. `ENABLE_GUIDE_ASSIST=true` 상태의 `/v1/guide-assist`에서 `model_key=truck31146-real-review`를 사용합니다. 앱은 설정에서 개발 도구를 펼친 후 31146 가이드의 **실사진 모델 점검**에서 이 경로를 사용합니다. CPU도 지원하며, 정상·오류 사진이나 개인 학습 폴더는 실행에 필요하지 않습니다.

## 제공 파일

- DINOv2 기반 가중치와 Apache 2.0 고지, 독립 추론 코드.
- 정상 95장·오류 50장에서 학습한 2개 LoRA 판단층과 2개 고정 특징 비교군의 텐서 가중치.
- 전처리, 모델 설정, 의존성, SHA256, 집계 평가 결과.
- 사진/특징 캐시/개별 예측/로그/PC 이름/사용자 경로/인증정보 제외.

앱의 검색·부품·가이드·자세 추정은 여러 모델로 나뉩니다. 이 Release는 v60 실사진 참고 모델이며 모든 과거 모델이나 미디어가 포함된 완성 앱 배포가 아닙니다.

## 업로드 전 설명서·실사진 대조

공식 설명서 5·10·27쪽을 렌더해 확인했습니다.

| 검토 항목 | 실사진 관찰 | 모델 실행 결과 |
|---|---|---|
| 2단계 · 5쪽 | 빨간 받침 위 긴 회색 판 장착 | 낮은 오류 점수; 자동 승인은 보류 |
| 11단계 · 10쪽 | 정상의 회색 경사 부품과 오류의 노출된 자리를 대조 | 두 사진 모두 높은 오류 점수; 구분 실패 |
| 40단계 · 27쪽 | 오류의 빨간 옆 돌기와 정상의 매끈한 덮개를 대조 | 두 사진 모두 높은 오류 점수; 구분 실패 |

40단계 항목의 정상 사진에는 바퀴까지 있어 이후 조립 상태입니다. 부품 유무를 대조했으며 같은 단계 정상·오류 쌍으로 채점하지 않았습니다. 대조한 5장의 실제 사진에서 배포용 모델과 원래 모델의 출력 차이는 **0**이었습니다. CPU 오프라인 추론, 공개 소스 서버에서의 실제 모델 HTTP 실행, 자동 승인·임의 부품 안내 차단을 확인했습니다. 촬영 입력은 요청 처리 후 삭제됩니다.

내부 시험은 오류 검출 6/16, 정상 오경보 27/37입니다. 동일 조립체·환경이며 오류 시험은 재사용 자료입니다. 새 환경의 독립 성능이 아닙니다. 시험 결과로 임계값/가중치를 바꾸지 않았고, 점수는 미보정 값이며 정확도가 아닙니다.

## 앱·3D·AR

고해상도 갤러리 거절 문제 수정과 APK 빌드를 완료했습니다. Unity에서 3D 렌더, 부품 이동, 사진 위 회전·확대, AR 모델 로드·회전·초기화를 검사했습니다. 31146 기하와 수정 동작은 초기 1~3단계이며 11·40단계의 특정 부품 3D는 연결되지 않았습니다. AR은 마커 기준으로, 실물 정렬·카메라 추적은 미검증입니다. 이번 Release에서 에뮬레이터 UI를 통한 전체 사진 선택/재촬영 검증을 완료했다고 주장하지 않습니다.

사진과 설명서 PDF는 배포하지 않습니다. [공식 설명서](https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6497655.pdf)를 별도로 참고하세요.
