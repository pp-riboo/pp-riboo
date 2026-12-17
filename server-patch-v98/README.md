# RIBOO v98 | Mac에서 EC2에 적용하기

대상은 기존 ubuntu@13.125.241.136 한 대입니다. 먼저 서버 관리자가 익명 검사 허용과 학과 워커 사용 범위를 확인하세요. 적용 시 누구나 이 API로 제한된 검사 요청을 보낼 수 있습니다. 앱 위변조 검증이나 로그인은 없습니다. 기존 키를 철회하지 않습니다.

## 1. 준비

- 기존 Mac에 ZIP을 옮겨 풀고 터미널에서 압축을 푼 RIBOO-v98-Mac 폴더로 이동합니다. Python 3.9 이상과 OpenSSH가 필요합니다. 키를 이 폴더에 넣지 마세요.
- 기존 Mac에서 정상 접속해 온 SSH 설정 또는 에이전트를 그대로 씁니다. 별도 SSH 개인키를 쓰는 경우에만 각 명령 뒤에 --key "$HOME/.ssh/실제키이름.pem"을 추가합니다. 키 내용은 입력하지 않습니다. riboo-v5-device.zip은 구버전 앱 전용입니다.
- 기존 호스트 키 검증과 ubuntu 계정의 비대화식 sudo가 필요합니다. SSH 호스트 키 경고가 나면 관리자와 서버 지문을 확인하고 멈추세요. 원격 명령은 알려진 호스트만 허용합니다.
- 검토할 파일은 jobs.patch, device98.py, auth98.sql, install98.py, deploy_mac.py입니다. jobs.py는 전체 적용본입니다. GitHub 기존 710dfa4의 kang-ai/riboo-aws/inspections/jobs.py와 실서버 코드가 다르면 중단합니다. 그 경우 jobs.patch의 변경을 기존 코드에 병합하고 다시 테스트하세요. 해시 검사를 생략하지 마세요.

## 2. 실행

```sh
cd ~/Downloads/RIBOO-v98-Mac
shasum -a 256 -c SHA256SUMS
python3 deploy_mac.py check
```

check는 EC2에 임시 폴더를 만들고 지정된 5개 파일만 전송합니다. 서비스는 변경하지 않습니다. nginx -T에서 활성 사이트를 하나만 찾고 /opt/riboo-pilot과 riboo-pilot.service, 127.0.0.1:8000, 기존 jobs:production, 로컬 상태 및 의존성, SQLite 구문을 확인합니다. Preflight passed가 나올 때만 검사 요청이 없는 시간에 진행하세요.

```sh
python3 deploy_mac.py apply
```

- Backup 줄을 보관하세요. 서버에 자동 등록용 정확한 경로 하나만 추가하고 systemd StateDirectory 설정을 넣습니다. API가 잠깐 재시작됩니다. nginx 설정을 검증하고 재로드합니다. 기존 service.py, jobs.json, 워커, RDS 테이블과 권한, S3, TLS 인증서는 바꾸지 않습니다. 기존 서비스의 재시작 절차에 따라 설명서 S3·RDS 일치 검사와 만료 작업 정리는 실행됩니다.
- auth98.sql은 별도 SQLite /var/lib/riboo-auth98/auth.sqlite 전용입니다. 시작할 때 자동 실행되므로 RDS에서 실행하지 마세요. 데이터는 단일 EC2의 로컬 볼륨에 남습니다. 인스턴스 교체 시 재등록이 필요할 수 있습니다.
- Mac에서 자동으로 smoke98.py를 실행합니다. /healthz, 31146 설명서 96단계, 미인증 거절, 익명 발급·갱신, 존재하지 않는 작업의 인증 조회를 확인합니다. 새 ID 1개가 발급되고 실제 사진이나 워커 작업은 전송하지 않습니다. 별도로 python3 smoke98.py 로 재검증할 수 있습니다. SSH 전송 폴더는 매번 /tmp/riboo98.임의문자 아래에 생성되며 코드만 포함합니다.

## 3. 실제 시연 검사

v98 APK를 새 기기에 설치하고 31146 → 트럭 11단계 → 부품 사진 검사를 누릅니다. 파일 선택 없이 카메라가 열리는지 확인합니다. 권한 요청은 별도입니다. 공개 가능한 시연 사진을 선택해 서버 전송 후 접수, 워커 판정, 재촬영을 확인하세요. 앱 재시작 후 반복하고 기존 v97 기기에서도 확인합니다. 404/405가 오면 기존 수동 방식이 표시될 수 있습니다. 429는 요청 제한입니다. 학과 워커가 꺼져 있으면 등록이 성공해도 판정이 지연됩니다.

## 4. 복구

적용 도중 내부 검사에 실패하면 스크립트가 기존 파일 복구를 시도합니다. 외부 HTTPS 점검 실패는 네트워크 문제일 수도 있어서 자동 복구하지 않습니다. 적용이 끝난 뒤 복구하려면 아래 예시의 경로를 실제 Backup 줄로 바꾸세요.

```sh
python3 deploy_mac.py rollback --backup /var/backups/riboo98-20261218-123456
```

적용 이후 파일이 바뀌었으면 자동 복구가 중단됩니다. 수동 복구 시 /var/backups/riboo98-... 아래 jobs.py와 nginx.conf를 원래 경로에 복원하고 이번에 생성한 device98.py, auth98.sql, riboo-pilot.service.d/session98.conf만 서비스 밖으로 옮깁니다. sudo nginx -t, sudo systemctl daemon-reload, sudo systemctl restart riboo-pilot, sudo systemctl reload nginx 순으로 확인합니다. 인증 DB는 삭제하지 않습니다. 백업, DB, SSH 키, 서버 환경 파일은 공유하지 마세요.

## 5. API 및 운영 범위

- POST /v1/inspections/session, X-Riboo-Client 헤더 android-98, 본문 없음. 최초에는 access, refresh, ttl을 반환합니다. 갱신은 Authorization Bearer에 refresh를 넣으며 새 access와 빈 refresh가 돌아옵니다. 기존 refresh를 유지합니다. 검사 요청과 결과 조회에는 access만 사용합니다. 워커 권한은 부여하지 않습니다.
- 액세스 2시간, 갱신 30일 미사용 시 만료. 서버에는 인증값의 해시와 요청 제한용 네트워크 해시가 저장됩니다. 만료 행은 다음 성공한 발급 때 정리합니다. 기존 검사 사진 처리 정책은 유지됩니다.
- IP당 신규 30건/시간, 전체 신규 180건/시간, 기기당 검사 6건/분, 익명 검사 전체 300건/시간입니다. 기존 nginx의 사진 제한도 유지됩니다. 공유망에서 제한될 수 있습니다. 관리자가 devices의 해당 id에 blocked=1을 설정하면 해당 인증을 차단합니다. 재설치 시 다른 ID를 받을 수 있으므로 일반 서비스 공개 전에는 별도 사용자 인증 또는 앱 무결성 검증을 권장합니다.
- test98.py는 격리된 개발 환경용입니다. Python 3.11 이상, FastAPI, httpx, Pillow, PyMySQL이 필요합니다. 실제 FastAPI 라우트와 SQLite 및 합성 이미지를 사용하고 MySQL, S3, 학과 서버는 대역으로 테스트합니다. 운영 서버에 테스트 의존성을 설치하지 마세요.

