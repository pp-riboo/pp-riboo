# 리부 팀원용 실행 안내 · 예비판

## 팀원용 통합 실행기

**[Windows 실행기 ZIP 다운로드](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-launcher-v1/Riboo-Launcher-v1.zip)** · [Android v89 APK](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-android-v89/Riboo-Guide-v89.apk)

1. Windows 10/11 x64에서 ZIP 전체를 쓰기 가능한 짧은 경로에 풀고 **Start-Riboo.cmd**를 더블클릭하세요. 예비 브랜치를 복제했다면 저장소 최상위의 같은 파일을 실행하세요.
2. 처음에는 **4번**으로 두 모델을 점검하세요. 지원 GPU가 없으면 **6번**으로 경량 검사만 점검할 수 있습니다.
3. **1번**은 PC 주력 모델, **2번**은 경량 모델입니다. 31146의 단계와 사진을 선택하거나 합성 예시로 연습하세요. **3번**은 Android 앱의 USB 검사에 연결하며 **5번**은 파일만 복구합니다.

첫 실행에는 인터넷과 .NET Framework 4.8이 필요합니다. 주력 모델은 CUDA 12.4와 BF16 연산을 지원하는 NVIDIA GPU, 호환 드라이버, 패키지 설치 전 10 GiB 이상 여유 공간이 필요합니다. 기존 Python을 설치하거나 가중치를 따로 옮길 필요가 없습니다. 주력 모델이 실패해도 경량 모델로 자동 전환하지 않습니다.

### 설치와 점검

전용 Python 3.12.16은 Astral GitHub 릴리스에서, [검사 자료 356개](https://github.com/pp-riboo/pp-riboo/releases/tag/riboo-team-v1)는 팀 릴리스에서 받습니다. SHA-256을 확인하고 실행할 때마다 압축 원본과 대조해 누락·손상된 파일을 복구합니다. 기존 Riboo-Team-v1.zip이 있다면 실행기 옆에 두어도 됩니다. 주력 검사에는 PyTorch 공식 cu124 저장소와 PyPI에서 여러 GB를 추가 설치합니다. .riboo는 실행기 전용 폴더입니다. 개인 사진을 넣거나 공유하지 마세요. 검사 사진은 로컬에서 처리합니다.

| 점검 | 명령 | 통과 기준 |
|---|---|---|
| 파일 | `Start-Riboo.cmd files` | 주력 5개, 경량 2개를 포함한 배포본 일치 |
| 주력 | `Start-Riboo.cmd check` | GPU BF16 연산, 96단계, 합성 3장 모두 RF-DETR과 내부 DINOv2 호출, ANGLE → REVIEW T032 → CLEARED |
| 경량 | `Start-Riboo.cmd lite-check` | 666단계, 2451곳, 합성 25세트 |
| 둘 다 | `Start-Riboo.cmd all` | 경량과 주력 모두 통과해야 종료 코드 0 |

주력 가중치는 riboo-v81, camera, surface, local, expert입니다. DINOv2가 riboo-v81에 포함되어 별도 파일이 필요하지 않습니다. 경량은 Mask.bytes와 Compare.bytes를 사용합니다. 검사 통과는 프로그램 동작 확인입니다. 실제 누락을 모두 검출하거나 정상 조립을 자동 승인하지 않습니다. 개인 사진을 필요로 하던 보조 비교는 공개 모델에 포함되지 않습니다.

### 오류가 나면

- E01~06은 ZIP 전체 압축 해제, Windows curl·tar·certutil 및 GitHub 연결을 확인하세요. E08은 다른 실행기 창을 닫고 다시 시도하세요.
- E09~14는 다운로드 또는 파일 검사 문제입니다. E11은 해시 불일치로 중단됐으니 다시 받으세요. E14는 .NET Framework 4.8을 확인하세요.
- E21~28은 설치 문제입니다. 네트워크, 여유 공간, 짧은 경로, 쓰기 권한, Microsoft Visual C++ x64 런타임을 확인하세요.
- E30~34는 NVIDIA 드라이버, CUDA 초기화, BF16, 실제 연산 호환성, GPU 메모리 순입니다. 2번으로 경량 모델을 사용할 수 있습니다.
- E40~44는 검사 실패입니다. 5번 후 4번으로 다시 점검하세요. E51~54는 ADB와 휴대폰 한 대의 USB 디버깅 승인, 포트 47181을 확인하세요. ADB가 없으면 사용 조건을 확인한 뒤 선택적으로 받습니다.
- 해결되지 않으면 선택 번호와 오류 코드만 공유하세요. 사진, 파일 경로, 기기 정보는 보내지 마세요.

## 기존 수동 설치판과 버전 이력

아래 명령은 별도 대용량 ZIP 기준입니다. 위 자동 실행기를 쓰면 수동 설치가 필요 없습니다.

[통합 ZIP](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip) 하나에 Windows용 주력 검사기와 경량 검사기, 합성 예시, 검사 가중치, 단계별 3D 자료가 들어 있습니다. 전체를 쓰기 가능한 짧은 폴더에 압축 해제하세요. 모든 실행 파일은 ZIP 최상단에 있습니다. 같은 검사기를 동시에 여러 번 실행하지 마세요.

| 목적 | 실행 | 준비 |
|---|---|---|
| 빠른 시연, 모바일과 같은 판정 | Run-Lite.cmd | Windows x64, .NET Framework 4.8 |
| 주력 모델로 31146 사진 검사 | Run-Core.cmd | 위 환경과 Python 3.12 x64(Tk 포함), CUDA 및 BF16 지원 NVIDIA GPU, 호환 드라이버 |
| 주력 검사기 자동 점검 | Check-Core.cmd | 주력 모델과 동일 |
| 경량 검사기 자동 점검 | Check-Lite.cmd | 경량 모델과 동일 |
| 휴대폰에서 주력 검사 호출 | Start-USB.cmd | 주력 모델 환경과 ADB, [Android v88 APK](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-mobile-v88/Riboo-Mobile-v88.apk) |

## 첫 실행

경량 모델은 인터넷 없이 실행됩니다. 주력 모델은 첫 실행 때 Core 폴더 안에 .venv를 만들고 공식 PyTorch CUDA 12.4와 PyPI 의존성을 수 GB 내려받습니다. 설치 시간이 걸리므로 발표 전에 Check-Core.cmd를 실행해 두세요. .NET C# 컴파일러로 로컬 3D 도우미 두 개를 빌드합니다. 이후에는 인터넷, Unity, 별도 모델 다운로드가 필요 없습니다. 설치가 중단되면 같은 명령을 다시 실행하세요. Python 명령은 python 또는 py -3.12로 실행할 수 있어야 합니다. 기존 환경을 쓰는 개발자만 RIBOO_ENV에 호환 Windows 가상환경 폴더를 지정하세요.

1. **주력 검사**에서 합성 연습 시작 → 다른 각도 예시 → 복구 예시 재검사를 누릅니다. 트럭 14단계에서 첫 사진은 다른 각도를 요청하고, 두 번째는 87087의 T032 자리를 강조하고, 세 번째는 같은 자리의 경고를 해제합니다. 이때 사진과 권장 3D 시점을 함께 봅니다.
2. **내 사진**은 truck-01~63 또는 helicopter-01~33에서 실제로 조립하려던 단계를 선택한 뒤 JPG·PNG를 엽니다. 조립체가 화면에 크게 나오고 이번 단계 부품이 보이도록 찍습니다. 경고가 나면 위치와 기준 형상을 확인하고 수정한 뒤 고친 사진을 엽니다. 같은 사진을 재사용하지 마세요. 처음부터 버튼과 단계 변경은 추적 중인 위치를 초기화합니다.
3. **경량 검사**에서도 단계를 고르고 사진을 선택합니다. 내장 합성 연습의 truck-14는 주력 연습과 다른 사진이며 경고 위치는 T031입니다. 두 연습 화면을 성능 비교로 사용하지 마세요.
4. **휴대폰 연결**은 [Android Platform Tools](https://developer.android.com/tools/releases/platform-tools)의 adb.exe를 PATH에 추가하거나 Core/platform-tools에 둡니다. Android 8 이상 ARM64 기기에 예비 APK를 설치하고 USB 디버깅을 허용한 기기 한 대만 연결합니다. Start-USB.cmd에서 READY를 확인한 뒤 레고 → 31146 → 설명서 단계 → USB 검사를 누릅니다. 합성 사진 3장 연습 또는 사진 선택 → 3D 수정 안내 → 고친 자리 다시 확인 순서입니다. 사진 검사는 휴대폰 경량 경로입니다. 창은 사용 후 Ctrl+C로 닫고 디버깅을 해제합니다. 연결이 안 되면 PC 화면으로 검사하세요.

## 결과 읽기

- REVIEW는 차이 후보, PERSISTS는 같은 위치의 경고 유지, CLEARED는 이전 경고 해제, QUIET는 보이는 부분에서 경고가 없다는 뜻입니다. 나머지는 각도 변경·보류·다른 위치 확인 요청입니다. 어떤 결과도 자동 조립 승인으로 해석하지 않습니다.
- PC에서 직접 고른 사진은 메모리에서 방향을 보정하고 메타데이터를 제거합니다. USB는 선택한 사진만 연결된 로컬 PC의 루프백 포트 47181로 전달합니다. 수신 요청은 일회용 표를 사용합니다. 학습·사진 저장·외부 전송은 하지 않습니다.
- Check-Core는 96단계 형상 연결과 앱 통신 형식, 합성 3장에 대한 모델 호출 및 재검사, 재사용 요청 거부를 검사합니다. Check-Lite는 666단계·2,451개 위치 자료와 합성 25세트를 검사합니다. 단계 수는 실물 인식 성공 건수가 아닙니다.
- 압축 해제한 파일의 무결성은 PowerShell에서 아래와 같이 확인합니다. 내려받은 ZIP 옆에서 실행하세요.

~~~powershell
Get-FileHash .\Riboo-Team-v1.zip -Algorithm SHA256
~~~

[릴리스의 SHA256SUMS.txt](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/SHA256SUMS.txt)와 비교하세요. 실행용 ZIP은 별도 릴리스에 있습니다. GitHub가 자동 생성한 Source code에는 대형 가중치가 없습니다.

## 학습 계보와 실제 판정

| 버전 | 학습과 적용 |
|---|---|
| v26·28 | 채택한 특징 추출기와 표면 모델을 카메라 정렬에 사용합니다. 정렬 가중치는 주력 검출기 추가 학습과 분리해 고정했습니다. |
| v35·39 | 3D로 투영한 부품 자리와 주변을 검사하는 국소 비교망을 개발했습니다. v39 기준망과 이후 학습한 상세 비교망을 함께 사용합니다. |
| v81 | RF-DETR-Seg Small 내부 DINOv2 마지막 블록과 출력 정규화층, 프로젝터, 검출·분할층을 미세조정했습니다. 5번째 에포크를 채택했습니다. 위치별 비교 점수와 3D 형상 변화 단서로 경고 후보를 정합니다. 정렬이 유효하면 검출 결과와 3D 위치를 대응하고 대응이 없으면 경고 없음이나 경고 해제를 보류합니다. |
| v82·83 | 387개 OMR 제품군에서 합성 5,000장과 마스크 156,126개를 만들었습니다. v81에서 이어 학습한 v83 선택본은 작은 부품 후보가 35→37/182로 늘었지만 전체는 212→211/526이었습니다. 검출기 기본값은 v81입니다. |
| v84·85 | 휴대폰용 영역 분리 모델과 위치별 비교 모델을 별도로 학습했습니다. v84 영역망과 v85 비교망 두 번째 에포크를 채택했습니다. |
| v86·87·88 | 모바일 가중치를 고정하고 내보내기, 화면 및 Android 검증을 진행했습니다. v88은 앱 버전입니다. |
| Team v1 | 재학습 없이 v81 기반 주력 경로와 v88 경량 경로를 묶었습니다. 개인 정상 사진과 참조 특징을 요구하던 보조 비교를 제외했습니다. |

**기존 31146 실사진 재검사**에서 개인 참조 자료를 제외한 주력 경로는 오류 위치 4/8, 정상 경고 0/15였습니다. 4장은 전부 트럭 27단계 한 사례의 서로 다른 구도였습니다. 17·19단계 두 사례는 놓쳤습니다. 정상 15장은 8장 경고 없음, 7장 각도 요청이었습니다. 기존 경량 평가 기록은 위치 1/8, 정상 경고 3/15였습니다. 위치 일치 기준이 달라 단순 배수 비교를 할 수 없습니다. 이 사진들은 기존 평가에 쓴 자료이고 배포하지 않습니다. 팀원은 합성 예시와 직접 촬영한 사진으로 실행을 확인할 수 있습니다.

[학습 및 평가 상세](https://github.com/pp-riboo/pp-riboo/blob/preview/guide-usability/demo88/Training.md) · [부품별 촬영표](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-mobile-v88/Riboo-31146-capture-v88.pdf) · [앱 시연 영상](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-mobile-v88/Riboo-Mobile-v88-demo.mp4)

추가 학습에는 [v81·v83 전체 가중치 및 로더](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-rf-v83/Riboo-RF-Weights-v83.zip)를 받으세요. DINOv2는 검출기 안에 포함됩니다. 과거 RF Windows 연구판은 검출 결과와 별도 경량 경고를 보여줍니다. 주력 검사 전체는 이 통합 ZIP의 Run-Core.cmd를 쓰세요.

## 출처와 고지

[RF-DETR Seg Small](https://github.com/roboflow/rf-detr)과 [DINOv2](https://github.com/facebookresearch/dinov2)를 프로젝트용으로 미세 조정하고 추론에 맞게 변환했습니다. Core/LICENSE-Apache.txt 및 Lite/THIRD_PARTY_NOTICES.md를 참조하세요. 31146 LDraw 모델은 Marc Giraudet의 [공개 모델](https://forums.ldraw.org/post-53867.html)을 단계별 메시와 시점 자료로 변환했습니다. 원 모델은 CC BY 2.0이며 부품별 출처와 라이선스는 Lite/unity/Assets/Yaneodo/Resources/AssemblyCredits.txt 및 Lego 폴더에 있습니다. LEGO 공식 앱이 아닙니다.
