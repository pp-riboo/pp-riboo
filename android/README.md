# RIBOO Android v100

[APK 바로 받기](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-v100/RIBOO-v100.apk) · [실사진 검증](SERVER.md) · [iOS 안내](../ios/README.md)

v99와 같은 서명으로 업데이트할 수 있다. 기존 AWS와 학과 서버에 변경할 사항은 없다. 아래 복원 절차는 APK를 직접 다운로드할 수 없는 경우에 사용한다.

휴대폰 APK를 만드는 명령은 PC에서 실행한다. 기존 저장소와 다른 새 폴더에서 시작한다.

```bash
git clone --depth 1 --filter=blob:none --sparse --branch App_Guide https://github.com/pp-riboo/pp-riboo.git riboo-mobile100
cd riboo-mobile100
git sparse-checkout set android
cd android
python make_apk.py
```

Windows에서는 마지막 줄 대신 Make-APK.cmd를 실행해도 된다. macOS에서는 python3 make_apk.py를 사용한다. 이미 APK가 있으면 덮어쓰지 않는다. 5개 파일을 결합하고 SHA256.txt의 값과 일치하는 RIBOO-v100.apk를 설치한다. 서명이 다른 앱은 바로 덮어쓸 수 없다. 기존 데이터를 확인하기 전에 앱을 지우지 않는다.




1. 31146 조립 단계에서 부품 사진 검사 → 서버 검사로 사진을 보냅니다.
2. 서버 오류 판정 후 앱이 위치를 찾으면 다음 위치로 원하는 부품을 고릅니다. 해당 부품의 3D 수정 안내에서도 같은 자리 재검사를 시작할 수 있습니다.
3. 조립을 수정하고 전체 형상과 해당 부품이 함께 보이는 새 사진을 선택합니다. 앱이 새 사진의 각도에 맞춰 선택했던 위치를 다시 찾습니다.
4. 서버 정상 응답과 휴대폰의 동일 위치 확인이 모두 성공하면 수정 전과 다시 찍은 사진이 함께 나옵니다. 표시 숨기기, 전체 보기, 현재 사진, 부품 보기를 사용할 수 있습니다. 설명서와 대조하고 다음 단계로 넘어갑니다.

처음부터 정상인 사진은 일반 정상 화면으로 표시합니다. 처음에 위치가 특정되지 않았다면 전후 비교를 만들지 않습니다. 재검사에서 위치가 가려지거나 차이가 남아 있으면 확인을 보류합니다. 검사 종료나 단계 변경 시 비교용 사진과 마스크를 해제합니다. 앱의 위치 표시는 내장 모델과 단계별 3D 자료로 추정한 결과입니다. 기존 서버는 사진별 상태를 반환합니다.
