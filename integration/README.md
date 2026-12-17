# RIBOO V5 · Android v101 시연 구성

[APK 복원 방법](../android/README.md) · [실사진 검사 결과](../android/SERVER.md) · [V5 학습 가중치](../kang-ai/lego-ai/results/v5_binary/b68a7128c2cb_m4/best.pt) · [R3 카메라](../kang-ai/lego-ai/service/v5/camera-r3/features.ts)

시연은 기존 학과 서버와 AWS를 사용한다. 앱을 사용하는 데 추가 배포, 가중치 교체나 재시작이 필요 없다. 앱은 서버에 설치된 워커 버전을 반환받지 않는다. 아래 V5 모델과 R3 파일은 팀 제출본의 해시로 검증했다. 실행 중인 서버 메모리의 모델과 동일한지는 별도 확인이 필요하다.

## 구성과 실행

- 앱은 [서버 검사 안내](../android/SERVER.md)에 따라 AWS HTTPS API로 사진을 접수한다. 오프라인에서는 내장 모델을 이용한다. 학과 서버에 설치한 모델과 앱 실행 파일은 별개다.
- 학과 R3 워커는 조립 사진의 대상과 시점을 파악하고 96단계 중 선택한 CAD를 Blender 4.2.1 Cycles로 렌더링한다. 정렬이 불확실하면 판정을 보류하고 재촬영을 요청한다.
- V5는 정렬된 정상 CAD와 질의 사진의 512×512 RGB 쌍을 DINOv3로 비교한다. [학습 코드](../kang-ai/lego-ai/training/v5_binary) · [판정 워커](../kang-ai/lego-ai/service/v5/worker-r1/worker.py) · [카메라 R3](../kang-ai/lego-ai/service/v5/camera-r3) · [AWS API](../kang-ai/riboo-aws/inspections/README.md) · [학과 브리지](../kang-ai/riboo-aws/campus/README.md)

## 제출 파일과 검증

Kang-ai의 6a509f3에서 학습된 [best.pt](../kang-ai/lego-ai/results/v5_binary/b68a7128c2cb_m4/best.pt), [R3 features.ts](../kang-ai/lego-ai/service/v5/camera-r3/features.ts), [분할 명세](../kang-ai/lego-ai/training/v5_binary/split.json), [평가 요약](../kang-ai/lego-ai/results/v5_binary/b68a7128c2cb_m4/result.json)을 반영했다. 학습 136제품과 검증 24제품으로 구분한다. 개별 예측은 공개 제출 트리에서 제외했다. 검증 수치는 학습 실행 기록이며 스마트폰 전체 흐름의 정확도를 의미하지 않는다.

R3의 디버그 문자열에서 작업 PC 경로만 제거했다. 모델 코드와 텐서 등 나머지 내부 항목은 원본과 동일하며 공개 합성 입력 세 장에 대한 CUDA 출력의 최대 절대 차이는 0이었다. [해시 목록](weights96.json)은 공개용 사본 기준이다. export_camera.py는 예전 Team v1 복원 실험용이다. 배포된 features.ts를 덮어쓰지 않는다.

저장소 루트에서 실행한다.

```bash
python integration/verify_submission.py --require-local-files
python integration/check_weights.py --camera
python integration/check_weights.py --backbone
```

첫 줄은 Python 3.12 표준 라이브러리로 파일과 해시를 확인한다. 두 번째는 PyTorch 2.6 CUDA, NumPy, Pillow 환경에서 44개 학습 텐서, 훈련·검증 분할, 코드 해시, 25 epoch와 임계값 0.47 등 워커 조건과 R3 출력을 확인한다. 세 번째는 DINOv3를 지원하는 Transformers와 접근 권한이 있는 사전학습 캐시가 필요하다. [모델 정의](../kang-ai/lego-ai/training/v5_binary/model5.py)의 facebook/dinov3-vitb16-pretrain-lvd1689m 리비전 5931719e67bbdb9737e363e781fb0c67687896bc를 오프라인에서 읽는다. 인증 토큰과 별도 라이선스인 백본은 저장소에 넣지 않는다. best.pt에는 학습으로 갱신한 파라미터가 있다.

서버 담당자는 승인된 환경에서 ~/lego-ai 배치와 GPU 할당, Blender 경로, 워커/기기별 인증 구성을 확인한다. 정상·오류·재촬영 사진을 보내 실제 결과를 확인한 뒤에만 운영 연동 검증으로 기록한다. 배포용 호스트, 계정과 인증 정보는 서버 설정으로 관리한다. 루트 server는 과거 API이며 V5 서비스는 kang-ai/riboo-aws의 검사 대기열과 학과 브리지를 사용한다.
