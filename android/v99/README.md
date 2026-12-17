# RIBOO Android v99 · 통합 모델 V5 연동

이 폴더는 휴대폰용이다. [학과 서버 패치](../../integration/V5)는 별도다. v99가 이미 설치돼 있으면 다시 설치할 필요가 없다. 기존 v98은 서버 판정만 받으며 아래 사진 표시 기능은 v99부터 지원한다.

휴대폰 APK를 만드는 명령은 PC에서 실행한다. 기존 저장소와 다른 새 폴더에서 시작한다.

```bash
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/pp-riboo/pp-riboo.git riboo-mobile99
cd riboo-mobile99
git sparse-checkout set android/v99
cd android/v99
python make_apk.py
```

Windows에서는 마지막 줄 대신 Make-APK.cmd를 실행해도 된다. macOS에서는 python3 make_apk.py를 사용한다. 이미 APK가 있으면 덮어쓰지 않는다. 5개 파일을 결합하고 SHA256.txt의 값과 일치하는 RIBOO-v99.apk를 설치한다. 서명이 다른 앱은 바로 덮어쓸 수 없다. 기존 데이터를 확인하기 전에 앱을 지우지 않는다.

31146 트럭 11단계 → 부품 사진 검사 → 서버로 검사 → 사진 선택 → 서버에 보내서 검사. AWS와 학과 서버로 선택한 사진이 전달된다. 오류일 때 휴대폰이 CAD와 내장 모델로 주황색 예상 위치를 추정한다. 다음 위치로 같은 종류의 다른 부품을 선택하고 3D 수정 안내에서 초록색 부품의 방향을 본다. 수정 후 다시 검사하고 정상 판정 뒤 직접 확인 버튼으로 이동한다. 위치 추정이 불가능하면 직접 부품을 비교하거나 다시 촬영한다. 서버 위치 좌표 수신과 실시간 AR은 이 화면의 기능이 아니다.

source 아래 세 파일은 기존 v98 Unity 소스에 같은 상대 경로로 적용할 앱 변경분이다. 서버 기능과 구분하기 위해 기존 앱 버전 코드를 유지했다. 개인 시연 사진과 인증 키는 포함하지 않았다.
