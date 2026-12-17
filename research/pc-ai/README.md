# RIBOO PC AI 연구 키트

**사진 한 장과 정상 조립 단계 CAD로 카메라 자세를 추정하고, 같은 각도에서 본 정상 기준 이미지를 만든다.** DINOv3 모델에는 검사 사진과 이 기준 이미지를 입력하면 된다. 불확실한 자세는 다른 각도로 재검사한다. 이 키트는 주력 v81 검사기와 함께 쓰며 DINOv3 분류기 자체는 포함하지 않는다.

[연구 키트 ZIP](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-pc-research-v1/Riboo-PC-Research-v1.zip) · [기존 가중치와 Core](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip) · [공유 범위와 원출처](SOURCES.md) · [모델 이력과 실측](RESULTS.md)

## 처음 1회

연구 ZIP을 새 폴더에 풀고 README.md가 있는 위치에서 실행한다. 예비 브랜치를 복제했다면 `research/pc-ai`로 이동한다. 자동 생성 Source code ZIP과 연구용 첨부 ZIP은 구성과 폴더가 다르다.

Rocky Linux용 예시다. Python 3.12, curl, CUDA 12.4 호환 NVIDIA 드라이버가 필요하다. 전체 판정은 BF16도 필요하다. 기존 Windows PC에서는 통합 실행기 4번 설치 후 `.riboo/runtime/python/python.exe`를 python 대신 사용할 수 있다. 학과 서버에서는 학습 및 추론 실험만 실행한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python get_core.py
python verify.py Core
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r Core/requirements.txt
python -m pip check
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

get_core.py는 공식 팀 ZIP 약 314 MB를 받고 해시 검증 후 211개 파일을 추출한다. 이미 Riboo-Team-v1.zip이 있으면 이 폴더에 복사해 두면 된다. 이미 Core 폴더가 있으면 get_core.py를 생략한다. 전체 파일 해시와 실행 버전은 [checksums.json](checksums.json)에 있다.

## 1. 정렬만 사용

```bash
python align.py Core Core/demo/1.png pose-out --stage truck-14
```

- `pose-out/reference.png`는 촬영 원본 크기의 정상 CAD다. `reference384.png`는 384 정사각형 패딩을 포함한다. 사진 질감과 조명을 복제하지 않는다.
- `pose.json`은 R, T, f, K, support, retake 및 다른 후보를 담는다. `maps.npz`는 정규화 깊이와 부품 ID다. `candidate2.png`와 `candidate3.png`를 대조해 대칭 물체의 반전 가능성을 확인한다.
- 실제 촬영한 JPEG·PNG는 두 번째 인자에 넣는다. 단계는 미리 지정한다. 출력 폴더는 새 이름이어야 한다. `HYPOTHESIS`는 정답 인증이 아니다.
- [좌표계·함수 호출·새 MPD 변환](GEOMETRY.md)에서 라이브러리 사용 예와 정렬 한계를 확인할 수 있다.

## 2. 주력 모델로 일괄 비교

```bash
python batch.py Core demo.csv predictions.jsonl --portable
```

합성 시나리오의 기대 결과는 ANGLE → REVIEW(87087, T032) → CLEARED다. --portable은 DepthRaster.exe와 Peel35.exe 대신 NumPy를 쓴다. GPU 추론은 그대로 사용한다. Windows에서는 기존 도우미 실행 파일이 있을 때만 옵션을 생략한다. Windows GPU에서 검증했으며 Rocky Linux 9.6 / RTX A5000 실기기 시험은 남아 있다.

[demo.csv](demo.csv)를 복사해서 image를 CSV 기준 상대 경로로 바꾼다. 독립 사진끼리 비교할 때는 매 행을 first로 둔다. 다시 찍은 경우만 angle, 수정 후 재검사는 again과 이전 경고 부품의 previous ID를 사용한다. 결과 파일에는 행 번호와 판정, 점수, 시간만 기록하며 사진 경로는 남기지 않는다. 기존 결과 파일은 덮어쓰지 않는다.

## 3. 요청 자료별 위치

| 요청 | 사용 파일과 범위 |
|---|---|
| 정렬용 가중치 | Core/weights/camera.safetensors 및 surface.safetensors. 정렬에는 이 둘만 로드 |
| 채택 v81 검사기 | Core/weights/riboo-v81.safetensors, local.safetensors, expert.safetensors 추가. [실험용 v81·83 로더](https://github.com/pp-riboo/pp-riboo/releases/tag/riboo-rf-v83) |
| CAD·설명서 | Core/config.json, Bindings.json, cad/*.npz 96개 및 cad/view-*.npz 96개. view와 Bindings는 단독 정렬에 불필요 |
| 새 제품 | cad.py, select_stage.py, views.py. 설명서 페이지와 UID는 별도 검증 |
| 기존 공개 학습 자료 | [v81 사용 순서](manifest/v81-public.json), [학습·개발 제품 목록](manifest/products.json), [학습 쌍](manifest/train.json), [개발 쌍](manifest/dev.json) |
| 자체 데이터 생성 | [생성·로딩 순서](DATA.md). prepare.py → generate.py → pairs.py |
| 훈련과 평가 | [v81 로그](logs/v81), [v83 로그](logs/v83), [연구 코드 발췌](reference), metrics.py. 과거 전체 재학습에는 별도 원본·연구 모듈 필요 |
| 사진·시험 정답 | 개인 자료와 보류된 시험 75개 제품의 식별자·시드·정답·개별 예측은 공개하지 않는다. [집계 결과](RESULTS.md)만 제공 |

## 4. 바로 볼 수 있는 신규 예시

[샘플 6쌍 다운로드](https://github.com/pp-riboo/pp-riboo/releases/download/riboo-pc-research-v1/Riboo-Diagnostic-Samples-v1.zip). 직접 설계한 조립체와 절차적 배경으로 제작했다. 기존 훈련·실사·성능 평가 사진과 구분한다. normal은 기준, query는 비교 사진이다. covered는 가림 정상 대조군이다.

[원본 배포 및 라이선스 안내](SOURCES.md) · [기존 추론 코드](https://github.com/pp-riboo/pp-riboo/blob/d2dcf430b417665632af5ff0ec4ac7b6d3804f0c/Team/Core/core92.py)
