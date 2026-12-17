# 3D 정렬을 독립적으로 쓰는 방법

`align.boot(core)`가 기존 Core의 Surface28과 RF-DETR-Seg Small 내부 인코더를 초기화한다. `align.estimate(c, vision, g, rgb)`에 노출 방향이 보정된 H×W×3 RGB uint8과 `c.model37('truck-14')` 또는 cad.py가 만든 g를 넘긴다. PNG가 아니어도 입력 가능하다.

1. `canvas28`은 긴 변을 384로 맞춰 384 정사각형 중앙에 검은 패딩을 붙인다. 반올림 후 실제 크기 w,h와 원본 W,H를 사용한다. 왼쪽 x0=floor((384−w)/2), 위 y0=floor((384−h)/2). 연속 픽셀 경계 좌표에서 입력→캔버스는 (x0+u·w/W, y0+v·h/H), 역변환은 ((x−x0)·W/w, (y−y0)·H/h)다. 픽셀 중심은 0.5부터 시작한다. 추가 디테일 크롭과 재투영은 기존 함수 내부에서 처리한다.
2. `see37(frame[None],vision)` → many28 → observe28이 전체 및 확대 관측을 결합한다. `fit38(g,frame[None],obs)`는 guess29를 내부에서 초기 f=2.4로 실행한다. guess29의 단독 기본값 1.516과 구분한다. 388개 방향 × 18개 롤의 초기 탐색과 국소 개선 후 여러 초점거리와 색상으로 순위를 매기며 1순위만 정밀 보정한다.
3. 행벡터 규약으로 X=(LDraw점−origin)/diameter, Xcam=X@R+T. origin은 상자 중심, diameter는 상자 대각선 길이(LDU)다. Xcam은 x 오른쪽, y 아래, z 전방이며 T는 정규화 길이다. R은 3×3 회전행렬, OpenCV 열벡터식 회전은 R.T다. 모델 기준 카메라 중심은 −T@R.T다. LDraw 배치 회전은 이 카메라 회전과 별도로 local@part_rotation.T+center로 먼저 적용한다.
4. 384 좌표 투영은 (192+192·f·Xcam.x/z,192+192·f·Xcam.y/z)다. f는 화면 반폭 기준 무차원 값이다. 원본 K의 fx=192f·W/w, fy=192f·H/h, cx=(192−x0)·W/w, cy=(192−y0)·H/h다. 사진 EXIF 초점거리나 왜곡계수를 측정한 결과가 아니다.
5. `confidence34`는 1순위 signals의 세 항목과 29도 이상 차이나는 후보와의 품질 차이를 0.55, 0.20, 0.16, 0.09로 결합한 0~1 점수다. quality와 signals는 최종 미세 보정 이전의 순위 근거를 포함한다. 확률로 해석하지 않는다. score<0.70 또는 빈 투영이면 재촬영을 요청한다. 반대 방향 후보, 부품이 가려진 경우, 큰 조립 차이와 반복 무늬는 별도로 검토한다. 다른 면의 비대칭 부품과 주변 연결이 드러나게 한 장 더 찍고 두 시점이 충돌하면 보류한다. 가림을 누락으로 학습시키지 않는다.

## 새 제품 변환

[공식 LDraw 라이브러리](https://library.ldraw.org/updates)에서 complete.zip을 준비한다. 연구 당시 파일의 SHA-256은 `5aa29ab0e89f8956922eb3ccee8bdc98b99c1b51f2766ca3419315b9ad210241`이다. 새 버전은 부품 형상·색이 다를 수 있다. 아래 중 한 방식으로 새 출력 파일을 만든다.

```bash
python prepare.py sets_lego_omr_full.jsonl
python generate.py complete.zip dev-small --id dev/0000
python cad.py complete.zip dev.npz --id dev/0000
python views.py Core dev.npz views-out
python align.py Core photo.png pose-new --cad dev.npz
python validate_pose.py Core dev-small dev.npz dev-check.json
```

`validate_pose.py`는 오직 dev/0000 검사용이다. RGB 4장으로 추론을 마친 다음에만 정답 시점과 마스크를 읽는다. 이 예제는 21026-1의 MPD 블록 8, 내부 단계 1, 부품 23개다. 직접 보유한 신규 MPD 입력은 다음과 같다.

```bash
python cad.py complete.zip direct.npz --mpd example.mpd --block 8 --stage 1
python select_stage.py product-index.json
python select_stage.py proposed.json --mpd new.mpd --family 999999
```

block은 FILE 순서 0부터, STEP·ROTSTEP은 1부터다. 단일 LDR도 지원한다. nested LDR은 상위 배치 단계에 합친다. 색·비강체·라이브러리 누락·텍스처·내장 DAT 등 미지원 요소는 임의 부품으로 대체하지 않는다. 새 제품 자동 후보는 12~120개 범위에서 목표 크기에 가까운 단계를 제안한다. 공개 train·dev와 같은 제품 번호는 거부한다. 과거의 체결·중복·라이선스 검사를 전부 통과했다는 뜻은 아니다. 별도 검토 후 분할을 고정한다.

| CAD 키 | shape, dtype | 의미 |
|---|---|---|
| x, t | V×3 float32, F×3 int32 | 정규화 정점과 0 기반 삼각형 인덱스 |
| origin, diameter | 3 float64, scalar | 원점과 단위 환산. 기존 배포본은 diameter를 config.stages에 저장 |
| owner, added | F int32, A int32 | 면별 부품 인스턴스 번호와 현재 추가 번호. 1부터, 0은 배경 |
| color, norm | F×3 float32 | 면별 RGB 0~255와 외적을 정규화한 법선 |
| palette | (N+1)×3 float32 | 부품별 RGB |
| view 파일 | rotation 26×3×3 float64, shift 26×3 float32, visible·contrast 26×(N+1) float32 | 권장 시점, 예상 노출 면적과 뒷면 대비 |

`views.py`는 164 해상도에서 앞·뒤의 다른 부품을 추적하고 384 기준 면적으로 환산한다. 생성되는 config.partial과 Bindings.draft는 연구용이다. 설명서 페이지와 실제 부품 UID를 사람 검토로 연결하고 누적 조립 순서, 중복 부품, 대체 부품 여부를 확인해야 한다. 배포 설정을 덮어쓰지 않는다. 미검증 초안은 실제 앱에 사용하지 않는다.
