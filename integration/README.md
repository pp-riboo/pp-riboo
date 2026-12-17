# 31146 통합 모델 인계

## 역할과 범위

1. R3가 사진과 단계 정보를 받는다. 기존 Team v1의 camera와 surface로 위치·표면 단서를 추정한다. 사진 1장, 3채널, 384×384 입력을 사용한다. 96개 CAD와 설정은 공개 Team v1의 체크섬과 대조한다.
2. R3가 정렬 신뢰도를 확인한다. 보류 시 재촬영을 요청한다. 통과 시 Blender 4.2.1 Cycles로 같은 시점의 기준 영상을 만든다.
3. worker-r1이 정렬된 정상 CAD와 입력 사진을 순서대로 받아 DINOv3 기반 V5로 비교한다. 자동 단계 진행은 꺼져 있다. 모델 정의는 [model5.py](../kang-ai/lego-ai/training/v5_binary/model5.py), 입력 검사와 판정은 [worker.py](../kang-ai/lego-ai/service/v5/worker-r1/worker.py)를 참고한다.
4. [AWS API](../kang-ai/riboo-aws/inspections/README.md)와 [카메라 워커](../kang-ai/lego-ai/service/v5/camera-r3/photo.py)는 별도 서비스다. v95 앱 시연은 내장 경량 검사로 녹화했다. 기존 루트 server는 과거 앱의 API다. V5 배포에 쓰는 경로는 kang-ai/riboo-aws이다.

## 제출 소스 확인

저장소 루트에서 Python 3.12로 `python integration/verify_submission.py`를 실행한다. 표준 라이브러리로 APK 조각, 제출물과 CAD 해시 및 주요 V5 소스를 점검한다. 서버용 파일이 없으면 파일명이 출력된다. `--require-local-files`를 붙이면 해당 파일이 빠졌을 때 종료 코드 2를 반환한다. 체크포인트는 실행하거나 역직렬화하지 않는다.

## 카메라 모델 복원

Windows에서는 루트의 `Start-Riboo.cmd check`로 공개 Core를 내려받고 환경을 확인한다. 아래 명령은 PowerShell에서 저장소 루트를 기준으로 실행한다. 기존 출력 파일을 덮어쓰지 않는다.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
& .\.riboo\runtime\python\python.exe -I -B integration/export_camera.py .riboo/team-v1/Core kang-ai/lego-ai/service/v5/camera-r3/features.ts
```

다른 환경에서는 Python 3.12, CUDA BF16 지원 GPU, [버전 목록](../research/pc-ai/checksums.json)과 [Core 패키지](../Team/Core/requirements.txt)를 맞춘다. [공개 Team v1 ZIP](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip)을 검증해 푼 뒤 Core 디렉터리를 첫 인수로 준다. 백본과 표면 가중치 및 설정의 해시를 확인하고 한 장 고정 크기의 TorchScript를 만든다. 내보낸 파일에는 생성 환경의 경로가 들어갈 수 있어 로컬에서 생성하고 Git에서 제외한다.

제출 전 GPU로 난수·영 입력 3개와 공개 합성 예제 3장을 대조했다. JIT 기본 최적화에서 영 입력의 최대 절대 차이 0.007374를 관찰해 출력 비교와 main의 카메라 호출에서 JIT 최적화를 껐다. 이 설정에서 여섯 입력 모두 최대 절대 차이 0이었다. 기존 PC 카메라 코드와의 출력 비교이며 학과 서버의 원래 features.ts와 동일하다는 증명이나 V5 분류 정확도 측정은 아니다.

## 추가로 받아야 하는 파일

- `kang-ai/lego-ai/results/v5_binary/b68a7128c2cb_m4/best.pt` 원본과 SHA-256. 워커는 실험명, 모델·리비전, manifest와 코드 해시, 입력 순서, 25 epoch, 임계값 0.47을 검사한다.
- `kang-ai/lego-ai/training/v5_binary/split.json` 원본. data5.py의 code_hash가 이 파일과 학습 소스 4개를 함께 읽는다. 서버에서 사용한 소스와 다르면 동일 버전의 원본을 받아야 한다. 분할 정보와 시험 자료는 공개 저장소에 넣지 않는다.
- 권한이 있는 환경의 `facebook/dinov3-vitb16-pretrain-lvd1689m` 캐시가 필요하다. 정확한 리비전은 model5.py의 REV를 따른다. 사전학습 파일과 토큰은 재배포하지 않는다.

워커의 기본 경로는 Linux 계정의 ~/lego-ai다. 승인된 실행 환경에서 디렉터리 배치를 맞추고 CUDA 장치 할당, OptiX, Blender 경로, 캐시를 확인한다. [시작 스크립트](../kang-ai/lego-ai/service/v5/worker-r1/start.sh)는 서버별 장치 구성을 전제로 한다. 서버 실행은 담당자의 권한과 기관 운영 조건을 확인한 뒤 진행한다. 정상·오류·정렬 보류 사진을 각각 보내고 API 회신과 재검사를 검증한 뒤에만 서비스 연결 완료로 기록한다.

