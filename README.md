# 리부 가이드 · 야 너도 할 수 있어!

레고 조립 사진을 현재 단계의 3D 모델과 비교하고, 수정할 자리를 확인한 뒤 다시 촬영합니다. 종이접기는 설명서를 선택해 움직임을 돌려 보면서 따라 합니다. 이 페이지는 **preview/guide-usability 브랜치의 Android v88** 기준입니다.

## 바로 실행하기

| 원하는 작업 | 받을 것 | 실행 |
|---|---|---|
| Android에서 앱 설치 | [APK 한 개](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-mobile-v88/Riboo-Mobile-v88.apk) | Android 8 이상 ARM64 기기에 설치하고 리부 가이드를 엽니다. |
| Windows에서 앱과 같은 검사 모델 실행 | [Windows 모델 ZIP](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-mobile-v88/Riboo-Windows-Model-v88.zip) | 전부 압축 해제 후 **Run-Riboo.cmd**를 두 번 클릭합니다. |
| 영상과 촬영표 보기 | [3분 시연 MP4](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-mobile-v88/Riboo-Mobile-v88-demo.mp4) · [31146 촬영 PDF](demo88/Riboo-31146-capture-v88.pdf) | 영상은 Android 가상 기기 녹화입니다. 촬영표는 8개 위치의 48장 체크리스트입니다. |
| Unity에서 개발 | [이 브랜치 전체 ZIP](https://github.com/pp-riboo/pp-riboo/archive/refs/heads/preview/guide-usability.zip) | 압축 해제 후 Unity Hub에서 unity 폴더를 엽니다. |

[릴리스 및 해시](https://github.com/pp-riboo/pp-riboo/releases/tag/riboo-mobile-v88) · [조작 방법](demo88/README.md) · [학습·평가 기록](demo88/Training.md) · [위치별 부품표](demo88/Parts.csv) · [실기기 점검표](demo88/Phone-check.csv)

휴대폰과 PC 모두 검사 모델을 기기에서 실행합니다. 기본 시연에는 사용자 계정, 개발자 PC, Python, GPU, USB 서버 또는 클라우드 연결이 필요 없습니다. 앱에서 USB 검사는 선택하지 마세요. 별도 대형 연구 모델과 서버가 필요한 개발용 메뉴입니다. PC용 묶음은 휴대폰과 같은 경량 모델을 독립적으로 실행합니다.

### Android 첫 실행

1. **레고 → 31146 헬리콥터 운송 트럭 → 사진 검사 연습**을 엽니다.
2. 트럭 14단계에서 정상 사진 검사 → 누락 사진 검사 → 사진 위 안내 → 3D로 고치는 방법 → 수정 사진 검사 → 15단계 미리보기 순서로 진행합니다.
3. 실물은 사진 검사에서 촬영 또는 앨범을 선택합니다. 단계를 모르면 트럭 또는 헬리콥터를 고른 뒤 사진으로 단계 찾기를 사용합니다. 오류 경고가 없어도 직접 확인하세요.
4. 실제 카메라 겹치기는 사진 위 안내 → 카메라 AR에서 확인합니다. 연습 사진은 완성 위치를 표시합니다. 실제 조립체를 비추고 정렬이 불안정하면 다른 각도에서 다시 시도하세요.

### Windows 첫 실행

Windows x64와 .NET Framework 4.8 환경을 사용합니다. 압축 파일 안에서 직접 실행하면 모델 경로를 찾을 수 없습니다. 쓰기 가능한 짧은 폴더에 모두 푸세요. Windows에 포함된 C# 컴파일러가 이 폴더의 소스를 빌드합니다. 다운로드한 코드와 SHA256SUMS.txt를 먼저 확인하세요.

- **Run-Riboo.cmd**를 열고 ① 합성 정상 → ② 합성 누락 → ③ 합성 복구를 순서대로 누릅니다. 트럭 14단계에서 87087의 한 자리가 표시됩니다.
- **내 사진 열기 · 재검사**에서 JPG 또는 PNG를 선택합니다. 제품 단계는 목록에서 직접 고릅니다. 다른 사진으로 고친 위치를 확인합니다. 사진은 메모리에서 처리합니다. 합성 연습과 실물을 섞지 마세요.
- 터미널에서 아래 명령으로 모델과 자산이 정상인지 검사할 수 있습니다.

~~~bat
Run-Riboo.cmd --check
Run-Riboo.cmd --audit
~~~

첫 명령은 트럭 14단계의 실제 추론 결과 QUIET → REVIEW (87087) → CLEARED를 확인합니다. 두 번째는 전체 666단계의 2,451개 위치를 불러오고 내장 합성 연습 25세트를 검사합니다. PC 도구는 단계별 사진 비교 전용입니다. 3D 조작과 AR, 단계 자동 검색은 Android 앱에서 사용하세요.

### 소스 및 빌드

~~~sh
git clone --branch preview/guide-usability --single-branch https://github.com/pp-riboo/pp-riboo.git
~~~

- Unity 6000.3.18f1에서 Android Build Support, SDK, NDK와 OpenJDK를 설치합니다. 최초 빌드에는 Unity 라이선스와 패키지·Gradle 의존성 다운로드가 필요합니다.
- Windows에서는 영문 경로에 두고 프로젝트를 에디터에서 닫은 상태로 **Build-Android88.cmd**를 실행합니다. 에디터 경로가 다르면 UNITY_EDITOR 환경 변수에 Unity.exe 전체 경로를 지정합니다. 이 스크립트가 예비판 인식에 필요한 출력 경로를 설정합니다.
- 결과는 unity/Builds/guide-preview/yaneodo-dev.apk에 있습니다. 이 빌드는 개발용 서명을 씁니다. 다른 PC에서 서명한 APK와 충돌하면 기존 앱의 진행 기록을 삭제하지 말고 서명을 먼저 확인하세요.
- [기기 내 모델 구조와 파일 목록](docs/mobile88.md) · [공개 자료 검증 스크립트](scripts/check-public-snapshot.py) · [사용 자료 및 저작자](THIRD_PARTY_NOTICES.md)
- 모델, 네이티브 라이브러리, 가이드와 20개 조립 영상은 이 브랜치에 포함됩니다. 대용량 APK는 Releases에 따로 있습니다. Git LFS는 필요 없습니다. [오프라인 화면 안내서](demo88/Guide.html)는 다운로드한 뒤 브라우저에서 열어 보세요.

## 확인된 범위

시연에는 성공 장면을 선택한 합성 사진이 쓰입니다. 모델이 매번 계산하더라도 이 결과를 실사진 성능에 더하지 않습니다. 여러 각도를 포함한 기존 31146 실사진 23장 중 단계 상위 3개는 19장입니다. 변경된 사진 8장 중 위치까지 맞은 것은 1장, 정상 15장 중 오경보는 3장입니다. 보류나 경고 없음은 완성 승인이 아닙니다. 실기기에서 AR 위치 안정성은 추가 확인이 필요합니다.

기존 연구·서버 스크립트와 과거 안내는 이전 실험을 재현할 때만 참고하세요. 이전 버전의 11·40단계 전용 실행기를 처음 시작하는 분은 사용할 필요가 없습니다.

[이전 연구 및 서버 구성 기록](README-previous.md)
