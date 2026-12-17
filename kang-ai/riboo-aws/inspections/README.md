# Riboo V5 검사 API와 학과 워커

AWS가 사진과 작업 상태를 관리한다. 학과 서버가 HTTPS로 작업을 가져와 카메라 정렬 → V5 보정 → 정상 CAD 렌더링 → DINOv3 비교를 수행하고 결과를 반환하는 구조다. 현재 [학과 서버 R3 워커](../campus/README.md)가 31146 작업을 수신한다. Unity 연동과 실사진 검증은 남아 있다.

## 기기에서 요청하기

기본 주소는 `https://192.0.2.10`이다. 아래 요청에는 역할별로 `Authorization: Bearer <토큰>` 헤더가 필요하다. 이 Mac의 기기 키는 `~/.ssh/riboo-v5-device`, 워커 키는 `~/.ssh/riboo-v5-worker`에 있다. 각 파일은 0600으로 유지한다. 키는 앱 소스, ZIP, 로그, 채팅에 넣지 않는다. 현재 기기 키는 시험용 1개다. 같은 키를 공유하면 작업 소유자도 같아지므로 다중 사용자 배포 전에 사용자별 인증을 적용한다.

| 호출 | 역할 | 동작 |
|---|---|---|
| POST /v1/inspections?product=31146&step=truck-01 | 기기 | JPEG 또는 PNG 원본 바이트를 전송한다. 202 응답에서 id, status, expires를 받는다. |
| GET /v1/inspections/{id} | 제출 기기 | 5초 간격으로 status, verdict, confidence를 조회한다. |
| POST /v1/worker/claim | 워커 | JSON 빈 객체를 보낸다. 작업이 없으면 204, 있으면 id, product, step_id, image(Base64 JPEG), lease, expires를 받는다. |
| POST /v1/worker/{id}/result | 워커 | JSON으로 lease, verdict와 선택 항목 confidence를 보낸다. 작업 권한 만료 시 409가 반환된다. |

사진은 Content-Type을 image/jpeg 또는 image/png로 지정한다. multipart는 지원하지 않는다. 최대 8 MiB, 2천만 화소, 가로·세로 각각 최소 32픽셀인 단일 이미지가 필요하다. 설명서에 등록된 제품과 단계 조합만 허용한다. 인증 오류는 401, 크기 초과는 413, 형식 오류는 415, 잘못된 이미지나 단계는 422, 요청 제한은 429다.

프로젝트 루트에서 아래 예시의 경로를 바꿔 실행한다. 워커가 없을 때는 대기하지 않도록 --wait를 생략할 수 있다.

```bash
python3 inspections/client.py 31146 truck-01 /path/to/photo.jpg --wait
```

queued는 대기, running은 처리 중이다. done이면 verdict가 normal(정상), error(조립 오류) 또는 retake(재촬영)다. unavailable은 판정 불가, expired는 기한 만료다. 두 상태 모두 조립 오류로 표시하지 않는다. expires는 Unix 초 단위다. 작업 수명은 15분이고 워커는 240초씩 최대 3회 작업을 배정받는다.

## 이전 범용 워커 예시 (현재 서버에서 실행 금지)

현재는 campus/bridge.py와 기존 R3 소켓을 사용한다. 아래 방식은 별도 어댑터 개발 시 참고용이다.

배정 GPU와 nvidia-smi를 확인한다. 워커 자체는 Python 3.9 이상 표준 라이브러리만 사용한다. 승인된 전용 계정으로 worker.py와 워커 키만 안전하게 전달한다. 키는 해당 계정의 ~/.ssh/riboo-v5-worker에 두고 권한을 600으로 설정한다. 공유 계정의 다른 이용자도 같은 파일을 읽을 수 있으므로 계정 접근 범위를 먼저 확인한다. AWS 자격 증명이나 DB 암호는 필요 없다.

예를 들어 GPU 0이 배정된 경우 아래처럼 1건을 처리한다. runner.py는 학과에 있는 실제 추론 코드에 맞춰 준비할 경로다. 모델과 어댑터는 패키지에 포함되지 않았다.

```bash
/usr/bin/python3 -B worker.py --once --gpu 0 --adapter /path/to/runner.py
```

워커가 CUDA_VISIBLE_DEVICES를 지정하고 /usr/bin/python3 -B runner.py 제품번호 단계ID 임시JPEG경로 순서로 호출한다. 어댑터는 190초 안에 표준 출력으로 JSON 한 개만 반환하고 로그는 표준 오류로 보낸다. 예를 들어 `{"verdict":"normal","confidence":0.97}`이다. confidence는 0~1 사이이며 생략 가능하다. 실패하거나 자료가 부족하면 `{"verdict":"unavailable"}`을 반환한다. 입력은 방향 보정 후 긴 변 최대 3072픽셀로 재인코딩되며 EXIF는 없다. 원본 해상도에 의존하는 카메라 파라미터는 실제 입력에 맞춰 확인한다.

--once를 빼면 반복 대기한다. --once --test-unavailable은 대기열의 다음 작업을 실제로 판정 불가로 종료하므로 테스트 작업만 있을 때 사용한다.

## EC2 배포 기록

- /opt/riboo-pilot에 최상위 service.py와 이 폴더의 jobs.py를 나란히 두고 기존 의존성에 Pillow 13.0.0을 추가했다. 적용된 systemd 파일은 이 폴더의 riboo-pilot.service, riboo-clean.service, riboo-clean.timer다.
- schema.sql의 riboo.v5_jobs 테이블과 전용 riboo_jobs 계정을 사용한다. /etc/riboo-pilot/jobs.json에는 DB 접속 정보와 토큰 해시만 둔다. 설정과 키는 배포본에서 제외했다.
- EC2 암호화 볼륨의 /var/lib/riboo-jobs에 처리용 JPEG를 임시로 둔다. 결과 접수 시 삭제하며 약 30초마다 만료 사진과 생성 후 24시간이 지난 작업 행을 정리한다. DB 백업에는 별도 보존 기간이 적용된다. S3에는 설명서만 저장한다.
- 합성 PNG로 202 등록, Mac 시험 워커 수신, unavailable 반환, 결과 조회, 잔여 사진 0건을 확인했다. 이후 학과 서버와의 통신 검증은 campus/README.md에 기록했다.
