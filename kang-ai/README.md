# Riboo AI 및 AWS 연동 코드

- `lego-ai/scripts`와 `configs`에 MPD 처리, 오류 생성, 렌더링, 데이터셋 구성 코드를 모았다.
- `lego-ai/training`에 초기 실험부터 V5까지의 학습·평가 코드를 수록했다. 최종 모델 코드는 `v5_binary`에 있다.
- `lego-ai/service/v5`에 학과 서버의 카메라 정렬, Blender 렌더링, 판정 및 워커 코드가 있다. 현재 구성은 camera-r3, worker-r1, aws-r3다.
- `riboo-aws`에 FastAPI, RDS 작업 큐, S3 설명서, HTTPS 설정과 배포 스크립트를 수록했다. [검사 API](riboo-aws/inspections/README.md)와 [워커](riboo-aws/campus/README.md)를 참고한다.

공개용 소스 스냅샷이다. 서버 주소 192.0.2.10, gpu.example.org, 계정·버킷과 SSH 파일명은 예시다. 운영 환경에 맞게 설정해야 한다. 학습 데이터, 개인 사진, 계정 키와 DB 암호는 포함하지 않았다. 기존 환경을 새로 설치할 때는 main에 추가된 V5 가중치와 CAD는 [인계 문서](../integration/README.md)를 참고한다. DINOv3 백본과 승인된 인증 정보가 별도로 필요하다. R3 코드에는 Python 3.9 호환 수정이 적용되어 있다.
