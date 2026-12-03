# 31146 팀 테스트

Windows에서 Python 3.12와 Python Launcher를 설치한 후 저장소 루트의 **start-31146.cmd**를 실행한다. 최초 실행은 의존성 설치에 인터넷을 사용한다. 콘솔에 서버 시작이 표시되면 브라우저로 [로컬 팀 테스트](http://127.0.0.1:8062)를 연다. macOS/Linux에서는 아래와 같이 실행한다.

```sh
python3.12 -m venv .venv-team
. .venv-team/bin/activate
python -m pip install -r research/truck_step61/requirements.txt
python research/truck_step61/serve.py
```

11단계의 **타일 누락** 또는 **긴 판 위치 오류**를 선택하고 **사진 검사**를 누른다. 40단계에서는 **타일 누락**을 선택한다. 오류가 검출되면 해당 부품을 원래 위치에 끼우는 3D 애니메이션이 열린다. **정상 예시로 재검사**를 누르면 새 입력을 서버에 보내 다시 판정한다. 직접 찍은 사진도 파일 선택기로 로컬에서 검사할 수 있다. Unity Android 앱은 같은 서버의 `/v1/guide-assist`를 사용한다. USB로 연결한 개발 기기에서 앱 주소가 루프백 8000이면 `adb reverse tcp:8000 tcp:8062`로 연결한다.

### 공개 기준과 검증 범위

저장소의 LDraw 부품 모형으로 여러 시점의 정상·누락·위치 오류 기준을 최초 실행 때 생성한다. 검사는 받은 이미지의 전경과 부품 영역을 기준 렌더들과 비교하고, 점수 차가 작거나 모형에 맞지 않으면 보류한다. 시험용 이미지는 등록 각도에서 조금 벗어난 시점으로 생성해 JPEG로 전송한다. API에는 예상 정답이나 원본 파일명이 전달되지 않는다. 로컬에 만들어지는 기준 캐시는 삭제 후 재생성할 수 있다.

공개 기준으로 확인한 범위는 합성 이미지이다. 중립색 배경에서 수작업 부분 모형과 비슷한 크기·방향의 사진이 필요하다. 다양한 책상과 완성 트럭 실사진에서의 정확도, 실기기 AR 마커 추적은 검증이 남았다. 종전 개발 환경의 실사진 평가(11단계 정상 2/2, 타일·판 오류 각각 1/2, 40단계 옆면 오류 4/4)는 별도의 실사진 기준을 쓴 결과다. 사용자의 사진·파생 특징·APK·녹화 영상은 공개 묶음에 포함하지 않는다.

자동 재현 명령은 활성화된 환경에서 `python research/truck_step61/verify_team.py`이다. 실제 업로드 API로 세 오류, 새 정상 입력, 빈 이미지 보류를 검사하고, API가 지정한 부품의 3D 애니메이션을 디코딩해 시작·끝 프레임이 다른지 확인한다. [LDraw 출처와 라이선스](../unity/Assets/Yaneodo/Resources/Lego/truck31146-repair-attribution.txt) · [공식 설명서](https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6497655.pdf)
