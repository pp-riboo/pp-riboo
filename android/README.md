# RIBOO Android v101

[APK 바로 받기](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-v101/RIBOO-v101.apk) · [실사진 검증](SERVER.md) · [iOS 안내](../ios/README.md)

v100과 같은 서명으로 업데이트할 수 있다. 기존 AWS와 학과 서버에 변경할 사항은 없다. 아래 복원 절차는 APK를 직접 다운로드할 수 없는 경우에 사용한다.

휴대폰 APK를 만드는 명령은 PC에서 실행한다. 기존 저장소와 다른 새 폴더에서 시작한다.

```bash
git clone --depth 1 --filter=blob:none --sparse --branch App_Guide https://github.com/pp-riboo/pp-riboo.git riboo-mobile101
cd riboo-mobile101
git sparse-checkout set android
cd android
python make_apk.py
```

Windows에서는 마지막 줄 대신 Make-APK.cmd를 실행해도 된다. macOS에서는 python3 make_apk.py를 사용한다. 이미 APK가 있으면 덮어쓰지 않는다. 5개 파일을 결합하고 SHA256.txt의 값과 일치하는 RIBOO-v101.apk를 설치한다. 서명이 다른 앱은 바로 덮어쓸 수 없다. 기존 데이터를 확인하기 전에 앱을 지우지 않는다.

## 서버와 휴대폰에서 같은 순서로 확인하기

1. 31146 트럭 11단계에서 부품 사진 검사를 누른다. 서버 검사가 기본이며 사진을 선택하기 전에 휴대폰 검사로 바꿀 수 있다. 휴대폰 검사는 사진을 외부로 보내지 않는다.
2. 촬영하거나 앨범에서 사진을 고른다. 검사 후 차이가 있으면 주황색 표시를 확대해서 보여 준다. 여러 위치가 있으면 다음 위치를 눌러 수정할 곳을 고른다.
3. 하단의 3D 수정 안내에서 방향과 위치를 확인한다. 이미 조립을 고쳤다면 오류 화면의 작은 고친 뒤 다시 찍기 버튼으로 바로 이동할 수 있다.
4. 고친 뒤 다시 찍기를 누르고 이전 사진에 표시된 위치와 부품 번호를 확인한다. 새 사진을 선택하고 같은 자리 재검사를 누른다.
5. 정상 판정과 위치 확인이 끝나면 수정 전후 사진을 비교한다. 사용자가 직접 확인해야 다음 단계로 이동한다.

처음부터 정상인 사진은 일반 결과 화면을 사용한다. 가려져 있거나 신뢰할 수 있는 위치를 찾지 못하면 다른 각도를 요청하거나 설명서로 안내한다. 휴대폰 검사에 있는 사진 위 안내와 서버 전송 동의 등 각 방식의 고유 기능은 유지한다.
