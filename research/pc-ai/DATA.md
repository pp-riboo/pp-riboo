# 합성 쌍을 만드는 순서

[고정 리비전의 OMR JSONL](https://huggingface.co/datasets/DylanRiden/sets_lego_omr_full/resolve/1a6ad2a6011d59188ad0c733876999c9812d5594/sets_lego_omr_full.jsonl)과 [LDraw complete.zip](https://library.ldraw.org/library/updates/complete.zip)을 원출처에서 받아 현재 폴더에 둔다. [출처별 조건](SOURCES.md)을 먼저 확인한다. Python 패키지는 [설치 안내](README.md)와 같다.

```bash
python prepare.py sets_lego_omr_full.jsonl
python select_stage.py public-index.json
python generate.py complete.zip train-small --id train/0000
python pairs.py train-small
python generate.py complete.zip dev-small --id dev/0000
python pairs.py dev-small
```

prepare.py는 JSONL 해시를 확인하고 지정된 424개 제품군만 .local 아래에 만든다. 이 두 표본에서 각각 9쌍과 2쌍이 생성됐다. [시점 검증 방법](GEOMETRY.md)에서 dev-small을 사용한다. 전체 분할은 아래와 같이 생성한다. 출력 디렉터리는 매번 다른 이름으로 지정한다.

```bash
python generate.py complete.zip train-all --id train
python generate.py complete.zip dev-all --id dev
python generate.py complete.zip train-more --id train/0000 --seed-offset 100
```

기존 이미지 원본을 복사하는 과정이 아니다. 배경을 합성 텍스처로 변경했다. 원래 라이브러리 버전과 다르면 부품이 달라질 수 있다. 생성에 실패한 쌍은 report.json에서 generated=false로 남는다. 집계에는 생성된 쌍만 쓴다. dev에는 시드 증강을 허용하지 않는다. `python examples.py complete.zip samples`는 OMR 없이 별도 진단용 6쌍을 만든다.

| 과거 분할 | 제품군 | 쌍 | 이미지 | 인스턴스 마스크 | 변경 / 가림 정상 |
|---|---:|---:|---:|---:|---:|
| 학습 | 387 | 2,500 | 5,000 | 156,126 | 2,300 / 200 |
| 개발 | 37 | 148 | 296 | 8,155 | 122 / 26 |
| 회귀 시험 · 별도 보관 | 75 | 300 | 600 | 17,588 | 253 / 47 |

기존 세 분할의 제품군과 RGB 해시 중복은 없었다. 과거의 회귀용 제품은 양쪽 모델이 한 번도 보지 않은 제품으로 간주하지 않는다. 이번 공개본에는 학습·개발 레시피만 있다. 기존 시험 제품의 재유입 여부는 별도 평가 담당자가 확인해야 한다.

## 입력과 정답

```python
from pairs import pairs
for normal, query, error, label, maps in pairs("train-small"):
    visible = maps["observed"][1] == label["slot"]
    break
```

- normal.png와 query.png만 분류 입력에 쓴다. repaired.png는 normal의 사본이다. 이름, 오류 유형, 슬롯, 자세와 마스크는 평가 및 학습용 보조 정답이다. covered는 부품이 존재하는 가림 대조군이며 오류가 아니다.
- RGB는 384×384×3 uint8이다. masks.npz의 truth는 가림 전 ID, observed는 두 장의 보이는 부품 ID다. cover·delta·blocked는 np.unpackbits(arr,axis=-1)로 복원한다. delta는 가시 변화 증거다. 실제 깊이 원본은 없고 CAD 투영 깊이를 raster.project로 계산할 수 있다.
- camera·offset·lens는 정답 R·T·f다. perturbed·moved·initial은 흔든 초기값, ref_color는 부품별 색이다. 제품 ID·단계·출처 행은 manifest/products.json, 실제 변경 정보는 생성된 label.json에 있다.
- 과거 학습 2,500쌍의 구성은 누락 1,000, 위치 700, 회전 300, 교체 170, 색상 130, 가림 200이다. 하나의 쌍에 동일 카메라와 조명을 사용한다. 자세·조명·팔레트·흐림·가림·JPEG 품질을 바꾼다. 노출 24픽셀 이상과 RGB 차이 8 이상인 증거가 max(10,노출 면적의 8%) 이상인 변경을 쓴다.
- [Practice-PNG.zip](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-mobile-v88/Practice-PNG.zip)은 시연용이다. 75장 중 기존 v82 세 분할의 RGB와 완전히 같은 사진은 없었다. 모든 이전 학습에서 독립됐다는 뜻은 아니다.
