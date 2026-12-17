# 야 너도 할 수 있어! · RIBOO

설명서만으로 따라 하기 어려운 레고 조립과 종이접기를 단계별 영상, 회전 가능한 3D 모형과 사진 검사로 돕는 Android 앱이다.

## V5 비교 모델과 서버

[팀 소스 설명](kang-ai/README.md) · [V5 학습](kang-ai/lego-ai/training/v5_binary) · [카메라 R3](kang-ai/lego-ai/service/v5/camera-r3) · [판정 워커](kang-ai/lego-ai/service/v5/worker-r1) · [검사 API](kang-ai/riboo-aws/inspections/README.md) · [서버 구성](kang-ai/riboo-aws/campus/README.md)

카메라 정렬 모듈이 31146의 위치와 시점을 추정한다. 정렬을 보류하면 재촬영을 요청한다. 통과하면 Blender 4.2.1 Cycles로 같은 시점의 정상 CAD를 렌더링한다. V5는 정렬된 기준과 사용자 사진의 512×512 RGB 쌍을 DINOv3와 학습된 비교 모듈로 판정한다. 두 모델의 판정 점수를 평균하지 않는다.

이 브랜치의 서버 주소와 계정은 예시다. 실제 서비스 접근 정보는 포함하지 않는다. 학과 서버와 AWS 이용은 해당 기관에서 승인한 범위 내에서만 한다. V5 체크포인트 best.pt, 학습 시점의 split.json, 승인된 DINOv3 백본이 별도로 필요하다. 통합 지원 도구와 CAD는 [main](https://github.com/pp-riboo/pp-riboo/tree/main/integration)에 있다.

| 브랜치 | 내용 |
|---|---|
| [main](https://github.com/pp-riboo/pp-riboo/tree/main) | 최종 제출 소스와 통합 모델 구성 |
| [Kang-ai](https://github.com/pp-riboo/pp-riboo/tree/Kang-ai) | V5 비교 모델 학습·추론, 카메라 워커와 서버 |
| [L_model](https://github.com/pp-riboo/pp-riboo/tree/L_model) | RF-DETR-Seg Small·DINOv2, 학습 코드와 공개 연구 자료 |
| [App_Guide](https://github.com/pp-riboo/pp-riboo/tree/App_Guide) | Unity v95, Android 설치 파일, 모델링과 출처 |
| [Demo_Materials](https://github.com/pp-riboo/pp-riboo/tree/Demo_Materials) | 제출용 발표자료, 보고서, 1분·전체 시연 영상 |
