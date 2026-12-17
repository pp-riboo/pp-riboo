> **[RIBOO V5 · 최종 배포 안내](../V5/README.md)** — 아래는 이전 버전 기록입니다.

# RIBOO V6.1 · 학과 공용 Python 3.9

**기존 운영 폴더에서 git pull을 하지 않는다.** 실행 중인 V6는 검사 때마다 해당 폴더의 코드와 가중치를 다시 읽는다. 별도 폴더에서 점검 후 검사 요청이 없을 때 전환한다. v98/v99 APK와 AWS API는 유지한다. 새 학습이나 가중치 교체는 없다.

## 기존 V6가 active인 팀용

팀의 기존 GPU 배정이 유효하고 다른 팀의 작업과 충돌하지 않는지 nvidia-smi로 확인한다. 기존 워커 계정에서 가상환경 없이 실행한다. 아래 명령은 기존 V6가 등록한 GPU를 유지한다. 기존 폴더 경로가 다르면 OLD만 변경한다.

```bash
cd "$HOME" &&
OLD="$HOME/riboo-v6-py39-final/integration/v6" &&
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/pp-riboo/pp-riboo.git riboo-campus61 &&
cd riboo-campus61 &&
git sparse-checkout set integration/v6 &&
cd integration/v6 &&
python3.9 -I -B test6.py &&
python3.9 -I -B deploy.py upgrade --gpu current --reuse "$OLD" &&
python3.9 -I -B deploy.py status
```

- upgrade는 ① 이전 Core에서 해시가 일치하는 누락 파일만 복사 ② TorchScript 3개 복원 및 전체 해시 검사 ③ AWS 권한·소켓 확인 ④ 공용 CUDA에서 합성 입력으로 V6 5개 모듈 추론 ⑤ V5에 합성 PNG 두 장과 R3에 합성 이미지 한 장을 로컬 소켓으로 전달 ⑥ 통과 후 AWS 연결 워커만 재시작 순서로 진행한다. 합성 검사는 기능 확인용이고 앱 판정·학습·정확도 측정에 쓰지 않는다.
- 전환 없이 검사만 하려면 upgrade를 check로 변경한다. 점검 실패 시 운영 설정은 바뀌지 않는다. 재시작 후 기동 확인에 실패하면 추가 설정을 제거해 기본 V5 복구를 시도한다. 예전 가상환경을 삭제하지 않으며 새 코드에서는 사용하지 않는다.
- 같은 경로에 다시 clone하지 않는다. 중단 후 재시도는 새 폴더의 integration/v6에서 마지막 명령들만 실행한다. 이전 V6 폴더가 없으면 --reuse와 뒤의 인자를 생략한다. 누락된 Core는 [팀 릴리스](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip)에서 해시 검증 후 가져온다. 최초 V5에서 전환할 때는 upgrade 대신 apply를 쓰고 current를 확인한 배정 GPU 번호로 대체한다. install도 apply와 같다. pip, venv, 관리자 권한, 외부 리스너는 사용하지 않는다. Core/requirements.txt는 과거 개발 환경 기록이며 학과 서버에서 설치하지 않는다.

## 확인

ready가 true이고 calls 다섯 개가 모두 양수여야 한다. V5 synthetic forward OK는 epoch 25, 임계값 0.47 규격의 유효한 응답을 뜻한다. 가중치 원본 동일성을 증명하지 않는다. R3 synthetic RETAKE는 단순 합성 입력에서 허용되며 Blender 성공은 실사진으로 확인한다. active, V6 configured, V6 command 모두 True인지 확인한다.

앱에서 31146 트럭 11단계의 오류·정상 사진을 각각 검사한 뒤 아래 명령을 실행한다.

```bash
journalctl --user -u riboo-aws-r3.service --since '10 minutes ago' -o cat | grep '^V6 ' | tail -16
```

- V6 calls에서 camera, field, detector, local, expert 순서로 실제 완료한 호출 횟수를 표시한다. V6 completed가 한 요청의 결론이다. V5가 normal이면 R3 및 V5 판정 경로도 응답한 것이다. V5가 retake이면 정렬 단계에서 종료했을 수 있다.
- V6 retained error 또는 unavailable은 기존 V5 경로의 오류·장애를 유지한 것이다. 해당 요청에서는 V6 5개를 호출하지 않는다. 기존 V5 오경보는 남는다.
- V6 incomplete, fallback은 정상 승인을 보류하고 재촬영으로 반환한다. 정렬 실패로 검출 단계를 생략하는 경우도 있어 0회만으로 설치 장애를 단정하지 않는다. V6_DIAG imports는 패키지, cuda는 GPU, weights는 모델 로딩, manifest는 파일, pipeline은 연산을 확인한다. timeout은 전체 205초 예산을 확인한다. 가이드와 실제 설치 버전이 다르면 관리자에게 문의한다. 로그 공유 시 계정, 경로, 키, 원본 사진을 제외한다.
- V5로 수동 복구할 때는 새 폴더에서 `python3.9 -I -B deploy.py rollback` 후 status로 active만 True인지 확인한다.

## 범위

V5와 Blender 및 R3는 팀 기존 서비스다. V6.1은 V6의 추가 검사 프로세스를 매 요청 종료하여 GPU 자원을 반납한다. 기존 R3와 V5의 상주 정책은 별도 관리 대상이다. V6에서는 RF-DETR 계열 검출기, 정렬·표면 특징, 위치 모델 두 개를 사용한다. 회전 전후의 신경망 신호 또는 밝기 대비가 일치하는 부품을 오류 후보로 잡는다. 위치는 앱에서 별도로 추정한다. [비교 기록](compare.csv)은 이전 V6 개발용 결과이며 독립 성능 보장이 아니다. 기존 Team/Core 및 kang-ai/lego-ai/service/v5/camera-r3의 소스와 라이선스를 유지한다.
