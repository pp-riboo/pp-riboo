# 야 너도 할 수 있어! · RIBOO

설명서만으로 따라 하기 어려운 레고 조립과 종이접기를 단계별 영상, 회전 가능한 3D 모형과 사진 검사로 돕는 Android 앱이다.

## PC 모델과 학습 자료

- Windows x64에서 `Start-Riboo.cmd files`로 [Team v1](https://github.com/pp-riboo/pp-riboo/releases/tag/riboo-team-v1)의 가중치·도구를 받아 무결성을 확인한다. `Start-Riboo.cmd lite-check`는 경량, `Start-Riboo.cmd check`는 CUDA 12.4와 BF16 지원 GPU가 필요한 Core 점검이다. [설치·문제 해결](Team/README.md)을 참고한다. PC 실행기는 기존 Core/Lite를 실행한다.
- [Core 추론](Team/Core/core92.py)에서 RF-DETR-Seg Small과 DINOv2 계열 특징을 사용한다. 공개 가중치 5개는 riboo-v81, camera, surface, local, expert다. 릴리스 ZIP과 내부 파일 검증값은 [체크섬](research/pc-ai/checksums.json)에 있다.
- [학습 소스](research/rfassembly)에서 vision81.py·fit81.py는 검출, detector83.py는 가시 부품 실험, student85.py와 phone85.py는 경량화 관련 코드다. 이전 실험 의존 코드가 포함된다. 전체 연구를 재학습하려면 원 데이터와 원래의 작업 디렉터리 구성이 추가로 필요하다.
- [공개 연구 키트](research/pc-ai/README.md) · [데이터 준비](research/pc-ai/DATA.md) · [출처와 사용 조건](research/pc-ai/SOURCES.md) · [지표](evidence/09_Metrics.csv) · [합성 자료 통계](evidence/10_Synthetic.csv). 개인 촬영 원본, 비공개 학습 자료와 시험 정답은 제외했다. 시연영상에는 시연을 위해 선택한 실제 조립 사진이 보인다.

| 브랜치 | 내용 |
|---|---|
| [main](https://github.com/pp-riboo/pp-riboo/tree/main) | 최종 제출 소스와 통합 모델 구성 |
| [Kang-ai](https://github.com/pp-riboo/pp-riboo/tree/Kang-ai) | V5 비교 모델 학습·추론, 카메라 워커와 서버 |
| [L_model](https://github.com/pp-riboo/pp-riboo/tree/L_model) | RF-DETR-Seg Small·DINOv2, 학습 코드와 공개 연구 자료 |
| [App_Guide](https://github.com/pp-riboo/pp-riboo/tree/App_Guide) | Unity v95, Android 설치 파일, 모델링과 출처 |
| [Demo_Materials](https://github.com/pp-riboo/pp-riboo/tree/Demo_Materials) | 제출용 발표자료, 보고서, 1분·전체 시연 영상 |
