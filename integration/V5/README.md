# RIBOO V5 · 학과 서버 팀원용

최종 통합 모델의 표시 이름은 **V5**다. 기존 분류기 단독 실행과 구별하려면 실사진 요청에서 `V5 calls`를 확인한다. 예전 배포 경로 이름은 기존 설정을 읽는 용도로만 쓰인다. 앱은 [Android v99 및 소스 변경분](../../android/v99)을 사용한다. 기존 v98에서도 서버 판정은 가능하지만 오류 사진의 위치 표시와 3D 수정 안내 연결은 v99가 필요하다.

## 1. 준비 및 사전 검사

기존 팀 워커가 정상 작동 중인 학과 서버에서 가상환경 없이 실행한다. 기존 운영 폴더에서 git pull을 하지 않는다. 기존 배정 GPU가 사용 가능한지 확인하고 검사 요청이 없을 때 진행한다. 이 절차는 팀의 기존 학과 서버 설치본이 있는 경우에만 사용한다.

```bash
cd "$HOME" &&
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/pp-riboo/pp-riboo.git riboo-final-v5 &&
cd riboo-final-v5 &&
git sparse-checkout set integration/V5 &&
cd integration/V5 &&
python3.9 -I -B deploy.py status &&
python3.9 -I -B deploy.py check
```

이미 새 폴더를 받은 경우 `cd ~/riboo-final-v5/integration/V5` 후 마지막 두 명령만 실행한다. check는 서버 설정이나 기존 프로젝트 코드를 바꾸지 않는다. 새 폴더에 이전 Core의 일치하는 데이터와 가중치만 복사하고 연산 그래프 3개를 복원한다. 공용 Python 3.9와 기존 GPU를 사용하며 pip, venv 생성, sudo, 포트 개방, DB 변경이 없다. Core/requirements.txt는 과거 개발용 버전 기록이므로 설치하지 않는다.

**V5 checks passed**를 확인한다. 이 시점은 아직 전환 전이다. 오류가 나면 서비스 전환을 중단하고 마지막 진단 문구만 전달한다. 하위 검사에서 V5 checkpoint and R3 camera hashes OK, AWS AUTH OK, ready true, 다섯 calls 양수, V5 synthetic forward OK가 나와야 한다. R3 synthetic RETAKE는 단순 도형에 대한 정렬 보류다. 이 경우 Blender 경로는 정상 실사진으로 확인한다.

## 2. 적용 방법 하나 선택

전환은 신규 요청과 처리 중인 요청이 없을 때만 한다. 두 방식 모두 전환 직전에 점검을 다시 실행한다. 서버의 공용 환경 및 서비스 설정 파일은 유지한다.

### 시연용 · 기존 실행기가 가상환경인 경우에도 사용하는 방법

```bash
python3.9 -I -B deploy.py demo
```

기존 AWS 연결 워커 한 개를 일시 중지하고 공용 Python으로 이 터미널에서 V5를 실행한다. R3와 분류기는 유지한다. V5 demo starting 뒤 AWS AUTH OK를 확인하고 터미널을 열어 둔다. 앱에서 사진을 검사한다. 모든 검사 종료 후 Ctrl+C로 종료하면 기존 워커를 다시 시작한다. SSH 강제 종료나 정전 시 자동 복구가 보장되지 않으므로 재접속 후 `systemctl --user is-active riboo-aws-r3.service`로 확인한다. 시연 프로세스가 종료됐고 기존 워커가 inactive일 때만 `systemctl --user start riboo-aws-r3.service`를 실행한다. 기존 설정이 가상환경을 쓰면 원래 서비스도 다시 그 설정으로 돌아가므로 관리 담당자와 별도 정리가 필요하다.

### 지속 적용 · status의 system python이 True인 경우만

```bash
python3.9 -I -B deploy.py apply &&
python3.9 -I -B deploy.py status
```

기존 프로젝트의 확인된 bridge6.py 한 파일을 백업하고 새 bridge5.py로 연결하는 실행기로 교체한다. AWS 연결 워커 한 개만 재시작한다. 새 폴더를 이동하거나 삭제하지 않는다. 최초 12초 기동 확인에 실패하면 백업으로 복구를 시도한다. 성공 후 active True, V5 launcher True를 확인한다. 기존 실행기가 다른 Python이나 가상환경이면 적용을 거부하므로 위 demo 방식을 쓴다. 이전 실행기 복구는 같은 새 폴더에서 `python3.9 -I -B deploy.py rollback`이다. 기존 소스나 설정이 예상과 다르면 강제로 덮어쓰지 않는다.

## 3. 실사진 확인

앱에서 31146 → 트럭 11단계 → 부품 사진 검사 → 서버로 검사. 11A·11B의 오류와 정상 사진을 따로 보낸다. 사진은 비공개로 보관한다. demo는 터미널에서 직접 확인한다. 지속 적용은 아래를 쓴다.

```bash
journalctl --user -u riboo-aws-r3.service --since '10 minutes ago' -o cat | grep '^V5 ' | tail -24
```

- V5 calls에 camera, field, detector, local, expert 각각 1 이상이면 해당 요청에서 다섯 모듈이 실행됐다. V5 completed의 화살표 왼쪽은 기존 분류 경로 응답, 오른쪽은 최종 판정이다.
- V5 part T025 27263 contrast는 해당 단계의 부품 인스턴스, 설계 번호, 판단 근거를 나타낸다. classifier-only alert는 기존 오류 신호만 있고 부위를 확정하지 못했다는 뜻이다. T025와 T026은 같은 설계 부품의 두 자리다.
- V5 incomplete는 정렬 실패 등으로 일부 추론을 생략한 경우다. fallback은 시간 초과·예외 등에 따른 안전 처리다. 기존 오류 신호는 보존하고 나머지는 재촬영으로 돌린다. retained unavailable은 기존 경로 장애다. V5_DIAG의 imports, cuda, weights, manifest, pipeline을 구분한다. 운영 키, 사진, 개인 경로, ID는 전달하지 않는다.
- AWS에는 기존 판정값만 전송한다. 서버의 위치 후보는 워커 로그에서 확인한다. v99 앱은 오류일 때 휴대폰 내장 모델과 CAD로 주황색 위치를 독립 추정한다. 위치를 못 찾거나 서로 다를 수 있다. [검증 내용과 한계](RESULTS.md)를 참고한다.
