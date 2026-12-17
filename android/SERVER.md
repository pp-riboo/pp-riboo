> **[RIBOO V5 · 최종 배포 안내](v99/README.md)** — 아래는 이전 버전 기록입니다.

# RIBOO v98 · Android

[앱 전체 ZIP](https://github.com/pp-riboo/pp-riboo/archive/refs/heads/App_Guide.zip)을 풀고 Windows에서 Make-APK.cmd 또는 저장소 루트에서 python3 android/make_apk.py를 실행한다. 5개 조각을 합친 뒤 SHA256.txt와 비교한다. APK는 ARM64, versionCode 98, 0.2.98-preview다. 같은 v98을 설치했다면 다시 받을 필요가 없다.

31146 → 트럭 → 11단계 → 부품 사진 검사로 진행한다. 첫 연결에서 AWS가 자동 등록한다. 카메라 권한을 허용하거나 사진 선택을 누른다. 서버에 보내서 검사를 누르면 선택한 사진 한 장이 AWS 대기열과 학과 추론 서버에 전달된다. 개인정보가 없는 사진을 사용한다. 인터넷 없이 사용할 경우 휴대폰 검사를 선택한다. 서버와 기기 모델의 판정 방식은 다르다.

서버 POST /v1/inspections/session, POST /v1/inspections, GET /v1/inspections/{job}을 사용한다. Android는 갱신용 인증값을 기기의 Keystore를 통해 암호화한다. 옛 서버에서만 수동 키 선택이 나타날 수 있다. 429는 요청 제한이다. 일반 사용자는 운영 키나 SSH 키를 받거나 서버를 배포할 필요가 없다.

## 확인한 범위

2026-12-18 Android 에뮬레이터에 배포 APK를 설치해 키 없이 서버 카메라 진입, 실제 AWS 접수와 학과 워커 응답, 3D 부품 안내와 재검사를 확인했다. 트럭 11단계 합성 누락 예시는 error, 합성 정상 예시도 error였다. 직접 API로 대조해도 같았다. 정상 예시에서 오경보가 발생했으며 실물 정확도를 뜻하지 않는다. 모델은 단계 판정을 반환하고 3D 화면은 설명서 기준 부품을 보여 준다. 위치를 자동 확정하거나 자동 승인하지 않는다.

[Mac에서 iOS 빌드](../ios/README.md) · [서버 관리자용 자료](https://github.com/pp-riboo/pp-riboo/tree/main/server-patch-v98)
