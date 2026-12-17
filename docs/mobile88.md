# v88 실행 모델과 파일

[시작 화면](../README.md) · [학습 방식과 측정 조건](../demo88/Training.md) · [평가 집계](../demo88/Evaluation.json)

| 기능 | 파일 및 방식 |
|---|---|
| 31146 상자 찾기 | Android의 ML Kit 숫자 인식과 Box31146, Box31146Shape, Box31146Layout 가중치 |
| 배경 분리 | Phone86/Mask.bytes · RGB 128×128 · 365,240바이트 |
| 단계 검색 | Phone86, Kit88의 단계별 146개 시점 기준 자료와 3D 재정렬 |
| 부품 위치 검사 | Phone86/Compare.bytes · 24×24, 12채널, 8가지 상태 · 224,232바이트 |
| 설계와 개체 ID | AssemblyParts.bytes, Guided81/Reference.bytes, Workshop, Phone86/Index.bytes, Kit88/Index.bytes |
| 수정 및 재검사 | PhoneFlow86.cs, PhoneMotion86.cs, PhoneResult86.cs 및 native88/final86.cpp |
| 네이티브 코드 | unity/Assets/Plugins/Android/arm64-v8a/libriboo84.so 및 unity/Assets/Plugins/x86_64/riboo84.dll |
| PC 기기 내 추론 | desktop88의 C# 코드와 Windows x64 라이브러리. Android와 가중치와 정렬 및 판정 기준을 공유하며 이미지 디코더는 다를 수 있습니다. |

상대 자산 경로는 unity/Assets/Yaneodo/Resources 기준입니다. 판정은 그 단계에서 추가해야 하는 각 위치와 가시 영역을 대조합니다. 사진에 없는 뒤쪽 부품의 상태를 확정하지 않습니다. 위치가 확실하지 않을 때는 다른 각도를 요청합니다. 합성 연습 이미지의 출처 표시는 사용자 진행 기록 보호를 위한 기능입니다.

검출기 RF-DETR-Seg Small과 내부 DINOv2를 미세조정하는 연구 모델에서 얻은 정보를 경량 비교망 학습에 활용했습니다. Android와 Windows에 들어가는 모델은 영역 분리망 84와 부품 비교망 85의 두 번째 에포크입니다. 86에서 가중치와 공통 임계값을 고정했습니다. 87과 88은 이 모델을 앱에 연결하고 가이드를 늘린 버전입니다. 89는 새 학습 실험이고 출시 대상에서 제외했습니다. ResNet18은 현재 단계 검사에 사용하지 않습니다.

시연에 필요한 기기 내 모델을 포함했습니다. 개인 사진, 사진별 임베딩, 연구용 체크포인트와 USB 검사 전용 서버는 포함하지 않습니다. USB 서버를 시작하라는 안내는 대형 모델을 이용하던 이전 실험의 조건입니다. 이 브랜치에서는 일반 사진 검사와 Run-Riboo.cmd를 사용하세요.

## 파일 확인

Python과 Pillow가 있는 개발 환경에서는 아래 선택적 확인을 실행할 수 있습니다.

~~~sh
python scripts/check-public-snapshot.py
~~~

이 검사는 Git 추적 파일, 해시, 비공개 경로와 일부 개인정보 패턴을 확인합니다. 앱이나 PC 도구의 실행에 Python은 필요하지 않습니다. Windows 모델 ZIP은 실행에 필요한 부분만 준비한 묶음이며 저장소 전체 검사 명령은 전체 소스에서 실행합니다.
