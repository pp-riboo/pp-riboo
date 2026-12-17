# RIBOO v101 · 팀원용 iPhone 빌드

[iOS 전용 소스 ZIP](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-v101/RIBOO-v101-iOS.zip)을 풀어 사용한다. ios, unity, native88을 같은 루트 아래에 유지한다. Android APK, AWS 키, 기기 ZIP, 모델 가중치, EC2 배포 도구는 iOS 빌드에 필요하지 않다. 공개 저장소에 인증서나 서명 파일을 추가하지 않는다.

v101에서는 시작 화면의 RIBOO 로고, 종이학과 블록을 확인한다. 서버 검사와 휴대폰 검사에서 각각 오류 위치 확대 → 다음 위치(여러 곳일 때) → 3D 수정 안내 → 고친 뒤 다시 찍기 → 새 사진 → 같은 자리 재검사를 진행한다. 수정 전과 다시 찍은 사진이 함께 보이는지, 부품 보기와 다음 단계가 동작하는지 확인한다. 서버 설정 변경은 필요 없다. 설치에 쓸 서명은 Mac에서 직접 선택한다.

## Mac 준비

1. Unity Hub에서 **6000.3.18f1**과 **iOS Build Support**를 설치하고 Editor 라이선스를 활성화한다. Python 3.9 이상과 Xcode를 설치하고 Xcode를 처음 실행해 구성 요소 설치를 마친다. Xcode 설정에서 팀의 Apple 계정을 선택한다.
2. 터미널에서 압축을 푼 폴더로 이동한다. 아래의 다운로드 폴더명은 실제 압축 해제 위치에 맞춘다. 번들 ID 예시는 팀에서 서명할 수 있는 고유 값으로 바꾼다. 출력 폴더는 새 경로를 사용한다.

```bash
cd ~/Downloads/RIBOO-v101-iOS
python3 ios/build.py --out "$HOME/RIBOO-iOS-101" --bundle org.ppriboo.riboo.preview
open "$HOME/RIBOO-iOS-101/Xcode/Unity-iPhone.xcodeproj"
```

3. Xcode에서 **Unity-iPhone** 타깃 → **Signing & Capabilities** → **Automatically manage signing**을 선택하고 Team과 Bundle Identifier를 확인한다. 연결한 iPhone을 실행 대상으로 고르고 신뢰 및 개발자 모드 요청을 처리한 뒤 Run을 누른다. 카메라 권한을 허용한다. 서명되지 않은 Xcode 프로젝트만 생성하므로 이 과정 전에 설치 가능한 IPA는 없다. (로컬에서 팀 ID를 지정하려면 `--team <TEAM_ID>` 옵션을 사용할 수 있다.)
4. 별도 경로에 소스만 만들려면 `python3 ios/build.py --prepare-only --out "$HOME/RIBOO-source-101"`를 실행한다. 생성된 Unity-iOS 폴더가 편집용 사본이다. 기본 실행은 사본을 만든 다음 배치 모드로 Xcode까지 내보낸다. 원본 Unity 파일은 변경하지 않는다. Unity 설치 경로가 다르면 `--unity` 옵션에 `Unity.app/Contents/MacOS/Unity` 실행 파일을 지정한다.

## 포함된 iOS 대응과 확인 순서

- `Main.unity`, 3D 모형, 설명서, 영상과 가이드를 복사한다. Android 전용 편집기와 네이티브 바이너리를 제외한다.
- **Keychain 인증 저장**(`Security.framework`), **31146 PDF 페이지 렌더링**(`CoreGraphics`/`UIKit`), **native88 경량 비교 코드 정적 링크**(`Riboo86.cpp`), **iOS 갤러리 사진 선택기**(`PhotosUI.framework` `PHPickerViewController`), **iOS 상자 번호 OCR**(`Vision.framework` `VNRecognizeTextRequest`)을 포함한다. 서버 등록 요청의 `android-98` 문자열은 현재 서버가 요구하는 프로토콜 값이다.
- 레고 31146 트럭 11단계의 설명서와 3D를 열고 부품 사진 검사 → 카메라 촬영 또는 사진 선택 → 서버 전송 → 결과와 재검사를 확인한다. 서버와 학과 워커는 이미 운영 중이며 배포 스크립트를 다시 실행하지 않는다. [Android v101 검증 기록](https://github.com/pp-riboo/pp-riboo/blob/App_Guide/android/SERVER.md)를 확인한다.
- 앱 종료 후 다시 열어 Keychain 갱신, 비행기 모드에서 휴대폰 검사, 영상 재생, 종이접기 회전과 완료 화면을 각각 확인한다. 개별 부품 전용 ONNX 플러그인(`riboo_parts`)과 ARCore 마커 기능은 Android 전용이며 iOS에서는 기존 대체 경로를 사용한다.
- Mac Unity 6000.3.18f1 내보내기 및 Xcode 실기기(arm64) 컴파일·링크 검증 완료. 문제가 생기면 출력 폴더의 `unity-ios.log` 또는 Xcode 첫 오류를 확인한다. 로그 공유 전 계정, 경로, 기기 ID와 인증값을 제거한다. 링크 오류는 `UnityFramework`의 Compile Sources에서 `Riboo86.cpp`, `Riboo98.mm`을 확인한다. 사진 전송 전 사용자 동의를 확인하고 민감한 사진은 사용하지 않는다.

[Unity iOS 빌드 문서](https://docs.unity3d.com/6000.3/Documentation/Manual/iphone-BuildProcess.html) · [Apple Keychain](https://developer.apple.com/documentation/security/keychain-services)
