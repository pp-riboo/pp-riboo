# RIBOO V6 · Python 3.9 전용 · 학과 서버 적용 및 복구

기존 v98 APK·AWS·R3·Blender·V5를 유지하고 학과 서버에서 검사 결과를 반환하기 직전에 부품 검사를 추가한다. **GitHub에 코드를 받는 것만으로는 운영 서버가 바뀌지 않는다.** 아래 작업은 기존 학과 추론 워커를 관리하는 계정에서만 실행한다. 관리자 권한, SSH 키 복사, 새 포트, Docker, 웹 서버가 필요 없다.

## 기존 Linux 설치 중 graph mismatch가 나온 경우

기존 integration/v6 폴더에서 아래 명령을 실행한다. 이전 Linux 빌드가 만든 세 파일만 자동 재생성한다. 새로운 파일의 SHA-256이 기준과 일치해야 교체한다. 다른 해시나 심볼릭 링크는 보존하고 중단한다. 별도 삭제나 가중치 재다운로드가 필요 없다.

```bash
git pull --ff-only origin main &&
python3.9 -B assets.py &&
python3.9 -B deploy.py install &&
python3.9 -B deploy.py status
```

## 적용

검사 요청이 없는 시간에 진행한다. 설치 마지막에 기존 AWS 연결 워커 한 개만 재시작한다. 기존 V5와 카메라 서비스는 유지한다. 이전에 받은 V6 ZIP 대신 Python 3.9용 새 ZIP을 사용한다. ZIP은 홈 디렉터리에 압축을 풀고 폴더를 유지한다. 공백 없는 영문 경로를 사용한다.

```bash
cd "$HOME"
unzip RIBOO-V6-py39.zip
cd RIBOO-V6-py39
python3.9 -B deploy.py install
python3.9 -B deploy.py status
```

- 이미 압축을 풀었다면 해당 폴더에서 마지막 두 줄만 실행한다. 기존 배포 경로와 동일한 홈에서 실행해야 한다. 기본 GPU는 팀 기존 워커 설정과 같은 물리 1번이다. 다른 GPU를 배정받았다면 install 명령 뒤에 --gpu 번호를 붙인다.
- Python **3.9** 및 같은 버전의 venv와 pip, Linux 사용자 systemd, NVIDIA CUDA 12.4 호환 드라이버와 BF16 지원 GPU, 수 GB의 여유 공간이 필요하다. `python3`가 3.9이면 명령의 `python3.9`를 `python3`로 바꿔도 된다. 시스템 Python을 교체하지 않고 `.venv39`를 사용한다. 이미 Python 3.9 가상환경을 제공받았다면 새 폴더에서 그 환경의 python으로 venv를 만들 수 있는지 먼저 확인한다.
- RF-DETR 학습 패키지 설치 없이 3.9에서 실행한다. 기존 5개 가중치의 원래 바이트와 `graphs.zip`의 연산 구조로 TorchScript 3개를 복원하고 해시를 검증한다. 모델별 입력 크기는 384×384, 검출기는 7개 뷰를 고정 사용한다. V5 서버의 DINOv3와 기존 Blender는 유지한다. [개발 PC 검사] Python 3.9.13 및 PyTorch 2.6.0+cu124에서 검증했다. 학과 Linux 서비스는 적용 후 확인이 필요하다.
- **GitHub에서 받은 경우** 저장소의 integration/v6 폴더에서 같은 명령을 쓴다. 필요한 Core는 [기존 릴리스](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip)에서 자동 복원한다. 학교망에서 다운로드가 막히면 전달 ZIP을 쓰거나 해당 릴리스 파일을 별도로 받아 `python3.9 -B assets.py /path/to/Riboo-Team-v1.zip` 실행 후 설치한다. ZIP과 개별 구성 파일의 SHA-256을 대조한다.
- 기존 경로는 ~/lego-ai/service/v5/aws-r3/bridge.py, 사용자 서비스는 riboo-aws-r3.service다. 기존 서버 주소와 인증은 그 파일에서 그대로 사용한다. 운영 파일을 GitHub의 예시 설정으로 교체하지 않는다. 기존 워커가 다른 위치나 방식으로 실행되면 설치를 중단한다.
- 설치 전환 전 파일, AWS 검사 권한, R3/V5 소켓, GPU 모델 5개 및 CAD 목록을 확인한다. 기존 서비스 원본을 덮어쓰지 않고 사용자 서비스에 90-riboo-v6.conf 설정 한 개를 추가한다. 서비스 시작 확인에 실패하면 추가 설정을 제거하고 다시 시작한다. 적용 후 폴더를 옮기거나 지우지 않는다.

## 실제 동작 확인 및 복구

status에서 active, V6 configured, V6 command가 모두 True인지 확인한다. 앱에서 서버 검사로 31146 트럭 11단계를 한 장 검사한 뒤 다음 명령으로 V6 처리 여부를 본다.

```bash
journalctl --user -u riboo-aws-r3.service -n 100 -o cat | grep '^V6 ' | tail -5
```

V6 completed는 추가 검사 완료, V6 retained는 기존 오류 또는 서비스 장애 유지, V6 fallback은 시간 초과나 실행 실패로 원래 판정을 사용한 경우다. 서비스가 켜졌다는 사실만으로 사진 검증이 끝난 것은 아니다. 설치한 폴더에서 아래 명령으로 기존 V5로 돌린다.

```bash
python3.9 -B deploy.py rollback
python3.9 -B deploy.py status
```

복구 후에는 active만 True다. 다시 적용할 때는 `python3.9 -B deploy.py apply`를 쓴다. 비교만 하려면 이미 준비된 환경에서 `python3.9 -B deploy.py check`와 `.venv39/bin/python -B shadow6.py --photo /path/to/photo.jpg --stage truck-11`을 쓴다. 비교 실행 시 할당된 GPU만 보이도록 환경을 설정한다. 개인 사진과 결과는 외부에 공유하지 않는다.

## 판정 기준과 한계

- 기존 V5가 error 또는 unavailable이면 그대로 유지한다. normal 또는 retake인 경우에만 같은 바이트로 독립적인 RF-DETR-Seg Small 기반 부품 검사를 추가한다. camera, surface, riboo-v81, local, expert를 재사용한다. Blender는 원래 R3 경로에서만 사용한다.
- 정렬이 불안정하면 배경을 줄여 재검사한다. 신경망 경고 또는 CAD상 밝은 무채색 부품 간 강한 밝기 차이가 있고, 180도 돌린 입력에서도 같은 부품의 투영이 겹치면 오류 의심으로 반환한다. 일반적인 누락·색상·위치의 확정 판정이 아니다. 강한 그림자와 가림에 주의한다. 정상은 V5와 부품 검사가 모두 통과해야 한다. V6 실패 시 원래 V5 결과로 돌아가고 이때 V5의 기존 오판도 남는다.
- 부품 검사 시간은 원래 V5 처리 시간을 합쳐 최대 약 205초로 제한한다. 서버의 240초 작업 기한을 고려한 값이다. 사진과 위치 정보를 디스크에 기록하지 않는다. 기존 앱에는 정상·오류 의심·재촬영 등만 표시된다. 위치 다각형은 비교 실행의 sites에만 있다.
- [비교 기록](compare.csv)은 과거 V5 실측과 로컬 GPU 재현 결과다. 개발에 참고한 4장과 같은 제품의 추가 14장을 구분한다. 추가 오류 9장 중 검출 3→5, 정상 5장 중 오류 경고 0→0, 정상 재촬영 0→1이다. 새 제품 일반화 또는 실제 서버 반영 후 성능을 보장하지 않는다.
- 소스 및 가중치 출처는 이 저장소의 Team/Core, kang-ai/lego-ai/service/v5/camera-r3, riboo-team-v1 릴리스다. 기존 오픈소스 고지와 외부 자료 조건을 유지한다. 팀 내부 전달 ZIP은 공개 업로드하지 않는다. `python3.9 -B test6.py`는 AWS를 호출하지 않고 응답 처리와 복구를 모의 시험한다.
