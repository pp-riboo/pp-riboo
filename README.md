# pp-riboo · 야 너도 할 수 있어!

Unity/C# Android 가이드 앱과 Python API, 레고·종이접기 비전 학습 실험 코드입니다. 가이드 선택, 촬영, 검사 결과, 3D 수정 안내, 재촬영 검증을 연결하는 프로젝트입니다.

## Android 가이드 예비판

**31146 상자 촬영**은 홈의 레고 상자 사진 검색에서 시작합니다. 번호가 가려져도 트럭·헬리콥터 그림이 함께 보이면 제품을 추천할 수 있습니다. 후보를 눌러 조립 가이드를 여세요. [학습 자료와 시험 결과](docs/box-31146.md)

**서버 없이 31146 낱개 부품을 찾아보려면** 로컬 시연판 `dist/31146-device-preview.apk`를 설치하고 **31146 → 낱개 부품 찾기**에서 촬영한다. 기기에 담긴 모델이 후보를 계산하며, 학교 AWS 로그인과 PC 연결은 필요하지 않다. [오프라인 시연 순서와 검사 범위](docs/loose-part-preview.md)

로컬 예비판의 **31146 → 낱개 부품 찾기**에서 사진과 비슷한 부품 번호와 모양을 비교할 수 있습니다. 한 개를 단색 바닥에 놓고 찍으면 설정한 분석 서버가 후보를 계산합니다. [로컬 실행과 실사진 검증 결과](docs/loose-part-preview.md)

31146 실사진 현장 시연판은 기기에서 11·40단계의 지정 부위를 확인하고 3D 수정과 재검사를 연결합니다. 에뮬레이터 비행기 모드에서 실사진 7장 중 6장의 정상·오류를 확인했고, 반대 각도의 오류 사진 1장은 보류했습니다. 시연용 참조 특징과 실사진 자료는 로컬에 보관합니다. [시연 순서와 검증 범위](docs/guide-rehearsal.md)

[예비 APK 내려받기](https://github.com/pp-riboo/pp-riboo/releases/tag/android-guide-preview-v2) · [31146 단계 안내와 외부 서버 설정](docs/guide-cloud.md) · [실사진 판정 범위·마커 및 빌드 방법](docs/guide-preview.md)

세 레고 작품은 설명서로 바로 시작할 수 있습니다. 31146은 96단계 공식 도면을 앱 안에서 넘기고, 10·12·27단계는 추가 조립 팁과 내 사진을 함께 볼 수 있습니다. 세 작품의 123단계 문구를 배포하는 읽기 전용 HTTPS 서버 설정이 포함됩니다. 상자 사진에서 레고 제품번호를 읽고, 설명서에서 부품을 열고, 31146의 11·40단계에서 사진 검사와 3D 수정·재검사를 이용할 수 있습니다. 종이접기는 정사각형 색종이 작품 4종의 회전·확대 가능한 3D 설명서, 기본형 10종의 단계별 튜토리얼을 제공합니다. 이 버전은 사용자 기기 확인을 기다리는 예비 브랜치에 있습니다.

## 현재 상태

**31146 팀 테스트** · Windows에서 Python 3.12 설치 후 `start-31146.cmd`를 실행하면 공개 3D 모형만으로 11·40단계 오류 판정, 부품 수정 동작, 정상 재검사를 시험할 수 있습니다. [검증 결과와 실행 조건](docs/truck31146-step61.md)

**학습 모델 제공:** [v60 실험용 모델 Release](https://github.com/pp-riboo/pp-riboo/releases/tag/truck-real-v60-experimental)에 기반 가중치·학습된 판단층·독립 추론 코드를 제공합니다. [설치 및 설명서/실사진 검증 결과](docs/model-release-v60.md)를 확인하세요. 정확도가 낮아 자동 조립 승인은 비활성입니다. 학습 사진과 개인정보는 포함하지 않습니다.

- 앱 화면, 단계 진행, 사진 선택/촬영 연결, 3D 회전·부품 표시, AR Foundation/ARCore 연결 코드가 있습니다.
- 레고 31040·21340의 LDraw 기반 기하와 31146의 수작업으로 재구성한 초기 3단계 기하를 포함합니다. 31146 전체 제품의 공식 OMR 모델이 아닙니다.
- 종이접기 가이드와 자체 제작 접기 기하/동작이 포함됩니다.
- 연구용 학습·추론 코드가 포함되지만, 실제 사진의 모든 오류를 판정하는 완성 모델은 아닙니다. 실제 촬영 평가와 실기기 AR 정렬 검증이 필요합니다.
- `fixture`는 화면/흐름 검사용 결과입니다. 실제 AI 결과로 간주하지 않습니다. 가중치나 검증 자료가 없는 실제 분석은 `unavailable`/보류로 처리해야 합니다.

## 공개본 구성과 제외 항목

이 저장소는 개발 폴더를 그대로 공개한 것이 아니라 별도로 만든 소스 공개본입니다. 원본 데이터나 기존 학습 기록은 삭제하지 않았습니다.

| 경로 | 내용 |
| --- | --- |
| `unity/` | Unity 프로젝트, C#/Java 코드, 셰이더, 재배포 고지가 있는 3D 자산 |
| `server/` | FastAPI API, DB/저장소 어댑터, 검사 계약과 테스트 |
| `research/` | 버전별 학습·평가·추론 스크립트; 데이터/가중치 미포함 |
| `assets/guides/` | 가이드 정의, 설명서 단계 인덱스, 기하 출처 고지 |
| `tools/`, `scripts/` | 데이터 준비/빌드/검증 도구 |
| `infra/` | 배포 설정 예제; 실제 비밀번호/주소 미포함 |

직접 촬영한 사진과 `wrong.zip`, 다운로드한 학습 사진/영상, 개별 사진 라벨·평가 출력, DB, 로그, 화면 녹화, APK, 서명키, 인증정보, 개인 경로, PC 식별자는 공개하지 않습니다. 공식 설명서 PDF·제품 표지·실사진 예제 및 가이드 영상도 묶지 않았습니다. v60 가중치는 별도 Release로 제공하며 Git 소스 이력에는 넣지 않습니다. 따라서 일부 미디어/연구 기능은 별도 자산을 준비해야 동작합니다. 미디어를 삭제한 완성 APK가 아니라 개발용 소스 공개본입니다.

## API 실행과 테스트

프로젝트 루트에서 Python 가상환경을 만든 후 실행합니다. 아래 PowerShell 명령에는 개인 경로가 필요하지 않습니다.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r server/requirements.txt
$env:PYTHONPATH = (Resolve-Path server).Path
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

다른 터미널에서:

```powershell
$env:PYTHONPATH = (Resolve-Path server).Path
.venv/Scripts/python.exe -m pytest server/tests/test_api.py server/tests/test_upload_limits.py -q
```

`server/.env.example`은 설정 예시이며 자동으로 읽히는 파일이 아닙니다. 필요한 값을 실행 환경에 설정하세요. 실제 모델이 없을 때 연구 플래그를 켜서 정상 결과를 만들어내지 마세요. 테스트는 임시 생성 이미지를 사용합니다.

## Unity 실행

Unity Hub에서 `unity/`를 열고 `unity/ProjectSettings/ProjectVersion.txt`의 Editor 버전 및 Android Build Support를 설치합니다. 유효한 Unity 라이선스가 필요합니다. `Yaneodo/1 Prepare Project and Scene`으로 장면을 준비한 후 Play 또는 Android 빌드를 실행합니다.

배치 빌드 예시(사용자 환경의 Editor 경로를 `UNITY_EXE`로 지정):

```powershell
& $env:UNITY_EXE -batchmode -quit -projectPath ./unity -executeMethod Yaneodo.Editor.BuildTools.BuildAndroid -logFile ./unity-build.log
```

공개본의 앱 식별자는 `org.ppriboo.yaneodo.dev`입니다. 카메라 AR 검증에는 ARCore 지원 Android 실기기가 필요합니다. 합성 이미지나 에뮬레이터 테스트는 실기기 AR 검증을 대체하지 않습니다. 이 공개본에서 새 APK 빌드를 완료했다고 주장하지 않습니다.

## 학습 재현 및 남은 작업

연구 스크립트는 버전마다 데이터 형식·의존성이 다릅니다. 소스만으로 즉시 전체 학습이 재현되지는 않습니다. 각 스크립트의 입력 경로와 `requirements*.txt`를 확인하고, 원본 배포처 이용조건에 따라 자료를 별도로 준비해야 합니다. 실험 결과 JSON, 분할 목록, 체크포인트는 공개본에서 제외되어 있습니다.

1. 제품·설명서 단계·부품 ID·정상/오류 유형·오류 위치 라벨을 갖춘 자료 준비.
2. 같은 오류 사례의 여러 각도를 하나의 그룹으로 묶어 학습/개발/독립 평가 분리.
3. 실제 정상 사진과 실제 오류 사진 모두로 오경보·누락·위치·단계 검색 평가.
4. 검증된 모델만 명시적으로 앱에 연결하고 재촬영·부품 수정·실기기 AR 검증.
5. 누락된 가이드 미디어를 이용조건 확인 후 로컬에서 재생성/확보.

AWS의 저사양 웹/API·DB 용도와 AI 학습/추론 서버는 별도로 구성합니다. 학과 AI 서버를 웹/DB/Docker 배포 서버로 사용하지 않습니다. `infra/` 예제를 실제 운영환경에 적용하기 전 해당 기관 제한을 확인하세요.

## 개인정보 및 라이선스

`python scripts/check-public-snapshot.py`로 공개 파일을 점검할 수 있습니다. 이 검사는 알려진 패턴을 확인하며 모든 비밀 유출을 수학적으로 보장하지는 않습니다. 새 촬영 자료·체크포인트·로그는 저장소에 추가하지 마세요.

외부 저작물 출처와 라이선스는 `THIRD_PARTY_NOTICES.md`를 참고하세요. 프로젝트 자체 코드의 공개 라이선스는 아직 정하지 않았습니다. GitHub 공개 설정만으로 별도의 오픈소스 라이선스가 부여되지는 않습니다.
