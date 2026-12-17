# 야 너도 할 수 있어! · RIBOO

**[Android v101 APK 다운로드](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-v101/RIBOO-v101.apk) · [iOS v101 소스 ZIP](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-v101/RIBOO-v101-iOS.zip) · [Mac 빌드 방법](ios/README.md)**

[Android 설치](android/README.md) · [V5 가중치와 모델 안내](https://github.com/pp-riboo/pp-riboo/tree/main/integration)

v101은 RIBOO 시작 화면과 공통 검사 화면을 사용한다. 오류가 표시되면 위치를 선택한 뒤 3D 수정 안내를 열고 고친 자리를 다시 찍는다. 새 사진을 검사하고 수정 전후를 직접 확인한 뒤 다음 단계로 이동한다. 기존 AWS와 학과 서버를 그대로 사용한다.

설명서만으로 따라 하기 어려운 레고 조립과 종이접기를 단계별 영상, 회전 가능한 3D 모형과 사진 검사로 돕는 Android 앱이다.

## v101 앱과 서버 검사

[Mac용 iOS 빌드 가이드](ios/README.md) · [검증 범위](android/SERVER.md) · [서버 배포 자료](https://github.com/pp-riboo/pp-riboo/tree/main/server-patch-v98)

현재 AWS에 자동 등록 API가 적용되어 있다. 앱 사용자와 iOS 빌드 담당자는 서버 배포 스크립트를 실행하지 않는다. iOS는 Xcode 내보내기 준비 단계이며 기기 검증 전이다.

[설치와 서버 연결 안내](android/SERVER.md) · [APK 복원용 ZIP](https://github.com/pp-riboo/pp-riboo/archive/refs/heads/App_Guide.zip)

31146 단계에서 **부품 사진 검사**를 누르면 서버에서 자동 인증한다. 키 파일이나 서버 주소 입력은 필요 없다. 학과 워커가 AWS에 접수된 작업을 처리한다. 앱에 운영 키나 서버 가중치를 포함하지 않는다. 이전 시연 영상은 v95에서 녹화했다.

## Android에서 시연하기

1. [앱 브랜치 ZIP](https://github.com/pp-riboo/pp-riboo/archive/refs/heads/App_Guide.zip)을 내려받아 짧은 경로에 압축을 푼다. Git으로 받은 경우에도 아래 절차가 같다.
2. Windows에서는 `android/Make-APK.cmd`를 실행한다. macOS나 Linux에서는 저장소 루트에서 `python3 android/make_apk.py`를 실행한다. 분할 파일 5개를 합치고 [원본 SHA-256](android/SHA256.txt)을 검사한다. 결과는 `android/RIBOO-v101.apk`다. 실행기는 기존 파일을 덮어쓰지 않는다.
3. ARM64 Android 기기에 APK를 복사해 설치하거나 Android Platform Tools로 `adb install -r android/RIBOO-v101.apk`를 실행한다. Android 개발·시연 빌드다. 서명 충돌 시 기존 앱을 임의로 삭제하지 않는다.
4. 레고 → 31146 → 단계별 사진 검사 → 트럭 → 11 → 서버로 검사를 선택한다. 오프라인에서는 휴대폰 검사를 사용할 수 있다. 사진에서 확인할 곳을 보고 3D 수정 방법을 확인한 뒤 같은 구도로 다시 검사한다. 다음 단계는 사용자가 확인한다. 종이접기는 기본형 또는 작품을 선택해 속도와 시점을 바꿔 가며 본다.

## 소스와 빌드

- [Unity 프로젝트](unity)는 Unity 6000.3.18f1, C#, Android Build Support, SDK·NDK·OpenJDK가 필요하다. Unity Hub에서 unity 폴더를 열고 Android 플랫폼으로 전환한 뒤 패키지 복구를 기다린다.
- Windows에서 Unity를 닫고 루트의 [Build-Android88.cmd](Build-Android88.cmd)를 실행한다. 파일명은 기존 실행기 이름이며 실제 버전은 [BuildTools.cs](unity/Assets/Yaneodo/Editor/BuildTools.cs)에서 guide-preview 출력에 대해 0.2.101-preview로 설정한다. 설치 위치가 다르면 UNITY_EDITOR에 Unity.exe 경로를 지정한다. 결과는 `unity/Builds/guide-preview/yaneodo-dev.apk`다.
- [앱 코드](unity/Assets/Yaneodo/Runtime) · [모델과 리소스](unity/Assets/Yaneodo/Resources) · [접기 제작 참고 코드](modeling/paper95) · [작품별 점검표](evidence/05_Paper.csv) · [단계와 부품](evidence/03_PartIndex.csv)
- [외부 출처와 라이선스](THIRD_PARTY_NOTICES.md) · [조립 모델 출처](unity/Assets/Yaneodo/Resources/AssemblyCredits.txt) · [패키지](unity/Packages/manifest.json). LDraw·OMR은 조립 모형 자료다. 종이접기 제작 스크립트에는 이전 단계에서 만든 리소스가 필요한 항목도 있다. 앱 빌드에는 완성된 리소스가 들어 있다.

| 브랜치 | 내용 |
|---|---|
| [main](https://github.com/pp-riboo/pp-riboo/tree/main) | 최종 제출 소스와 통합 모델 구성 |
| [Kang-ai](https://github.com/pp-riboo/pp-riboo/tree/Kang-ai) | V5 비교 모델 학습·추론, 카메라 워커와 서버 |
| [L_model](https://github.com/pp-riboo/pp-riboo/tree/L_model) | RF-DETR-Seg Small·DINOv2, 학습 코드와 공개 연구 자료 |
| [App_Guide](https://github.com/pp-riboo/pp-riboo/tree/App_Guide) | Unity v101, Android 설치 파일, 모델링과 출처 |
| [Demo_Materials](https://github.com/pp-riboo/pp-riboo/tree/Demo_Materials) | 제출용 발표자료, 보고서, 1분·전체 시연 영상 |
