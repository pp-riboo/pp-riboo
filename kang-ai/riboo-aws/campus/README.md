# 학과 서버와 AWS 연동 기록

2026-12-17에 ceprj2의 gpuuser 계정에서 riboo-v5, riboo-camera-r3와 새 riboo-aws-r3 사용자 서비스가 active인 것을 확인했다. 구형 riboo-camera는 꺼 둔다. 자동 시작을 등록했으며 재부팅 시험은 하지 않았다.

## 처리 경로

1. 앱 또는 Mac이 AWS에 JPEG/PNG를 보낸다. 예시는 제품 31146의 truck-01이다. 카메라 입력은 짧은 변 128픽셀 이상, 종횡비 6배 이내를 권장한다.
2. 학과 서버가 https://192.0.2.10/v1/worker/claim?product=31146 로 5초마다 대기 작업을 요청한다. 워커 키로 인증한다. DB·S3 직접 접속과 학과 서버 인바운드 포트는 필요 없다.
3. bridge.py가 JPEG와 단계 ID를 계정 내부의 ~/lego-ai/service/v5/runtime/camera-r3/photo.sock으로 전달한다. R3가 정렬에 성공하면 Blender 렌더링과 V5 비교를 요청한다. 대기 중인 브리지는 모델을 추가로 로드하지 않는다.
4. POST /v1/worker/{id}/result로 결과를 저장한다. done의 verdict는 normal, error, retake 중 하나다. unavailable은 서비스 문제 또는 유효한 판정이 없다는 뜻이다. expired는 작업 만료다. 모델 오류 점수는 신뢰도로 변환하지 않는다. 앱은 validated=false와 automatic_advance=false를 존중해 자동 진행을 보류한다.

대상은 truck-01~63과 helicopter-01~33이다. 31040과 21340의 설명서는 제공되지만 이 워커는 해당 검사 작업을 가져가지 않는다. 다른 워커가 없다면 15분 뒤 만료된다. 구형 inspections/worker.py를 함께 실행하지 않는다.

## 운영 명령

학과 서버 터미널에서 실행한다. check는 인증과 소켓 파일 존재 여부를 확인하고 실제 작업은 가져오지 않는다.

```bash
systemctl --user --no-pager is-active riboo-v5 riboo-camera-r3 riboo-aws-r3
/usr/bin/python3 -I -B ~/lego-ai/service/v5/aws-r3/bridge.py check
systemctl --user --no-pager show riboo-aws-r3 -p NRestarts -p ActiveState -p SubState
```

워커만 중지하려면 systemctl --user disable --now riboo-aws-r3.service 를 사용한다. 복구는 systemctl --user enable --now riboo-aws-r3.service 로 한다. journalctl 열람 제한은 별도의 로그 권한 문제다. sudo나 계정 그룹 변경은 필요 없다.

Mac의 setup.command는 SSH 호스트 키를 확인한 뒤 해당 사용자 계정에 워커 키와 코드, 유닛을 전송한다. 기존 파일 내용이 다르면 중단한다. 키를 다른 사람에게 전달하거나 ZIP에 포함하지 않는다. EC2 공인 IP 변경 시 인증서와 각 클라이언트 주소를 갱신한다.

Mac에서 로컬 모의 소켓 테스트는 python3 campus/test_bridge.py 로 실행한다. .venv/bin/python campus/check_roundtrip.py 는 **실제 AWS 대기열과 학과 GPU**에 합성 도형 한 건을 보낸다. 판정 정확도 검증용이 아니다.

## R3 Python 3.9 호환성

최초 합성 도형 테스트에서 AWS의 queued → running → unavailable을 확인했다. R3의 processing_failure는 pose_core.py 774행에서 Python 3.9가 zip의 strict 옵션을 처리하지 못해 발생했다. 같은 서비스가 자동 재시작하므로 active 상태만으로 판정 성공을 판단할 수 없다.

fix39.command는 해당 버전에 한해 strict가 명시된 zip 호출에 길이 검사 함수를 적용한다. 원본은 R3 디렉터리의 pose_core.py.before-riboo39에 보존한다. 이미 패치한 경우 다시 실행하지 않는다. 원복이 필요하면 학과 서버의 ~/lego-ai/service/v5/camera-r3에서 백업 파일을 확인한 후 아래처럼 복원한다. 원복하면 호환성 오류도 재발한다.

```bash
cp pose_core.py.before-riboo39 pose_core.py && systemctl --user restart riboo-camera-r3.service
```

## 2026-12-17 재검증

R3의 strict 호출 4곳에 호환 처리를 적용하고 세 서비스의 active 상태를 확인했다. 작업 f0b3ce56735fd41972af39a5f1c19ad6에서 동일한 합성 도형을 31146 / truck-01로 전송해 queued → running → done, verdict=retake를 확인했다. R3에서 정렬이 불확실하면 렌더링·V5 분류 전에 재촬영으로 반환한다. 이 테스트는 실제 제품의 normal/error 판정이나 모델 정확도를 검증하지 않는다.
