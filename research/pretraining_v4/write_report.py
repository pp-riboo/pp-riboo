"""Generate a factual report from completed results, never placeholder metrics."""
from common import *

def main():
    lego=read(ROOT/'results/lego/comparison.json');origami=read(ROOT/'results/origami/comparison.json');verification=read(ROOT/'verification.json')
    assert verification['all_checks_passed']
    old=lego['previous_v3'];new=lego['current']
    labels={'imagenet':'ImageNet 초기 특징','previous_v2_supervised':'이전 v2 지도학습 특징','self_supervised':'이번 자기지도 특징'}
    rows='\n'.join(f"| {labels[k]} | {100*v['accuracy']:.2f}% | {v['macro_f1']:.4f} |" for k,v in origami['metrics'].items())
    probe=origami['metrics']
    comparison='높았다' if probe['self_supervised']['macro_f1']>probe['imagenet']['macro_f1'] else '높아지지 않았다'
    previous='높았다' if probe['self_supervised']['macro_f1']>probe['previous_v2_supervised']['macro_f1'] else '높아지지 않았다'
    text=f'''# 작품 선정 전 추가 GPU 학습 v4

2026-11-28. 기존 공개 자료로 **레고 정상 참조 기반 누락 모델 6개 × 30 epoch**와 **종이접기 자기지도 특징 모델 20 epoch**를 실제 GPU에서 학습했다. 각각의 가중치·프로토콜·분할·결과를 별도 버전으로 보관한다. 새 데이터 다운로드는 없었고, 기존 모델·앱·APK·자동 승인 동작은 교체하지 않았다. 시연 작품과 초기 2+2종도 아직 미정이다.

## 레고: 참조 사진과 함께 작은 누락 영역 학습

기존 MAD-Real 460장(누락 124, fit 정상 246, calibration 정상 60, test 정상 30)을 사용했다. 이전 v3의 6개 fold별 학습/개발/평가 사진 목록을 그대로 유지했다. 평가 작품군의 fit 정상 사진은 허용된 지원 자료이며, 해당 작품군의 test 사진·마스크는 그 모델의 학습·개발에 넣지 않았다. 완전히 새로운 작품에 대한 zero-shot 결과는 아니다.

기존 v2의 ImageNet 특징 기반 검색 목록에서 같은 작품군의 정상 fit 참조를 선택했다. 자기 자신을 참조하지 않는다. 현재 이미지와 정상 참조의 여러 층 특징·차이를 결합하고, 작은 오류가 배경에 묻히지 않도록 전경/배경 BCE를 따로 평균했다. 실제 누락 이미지에만 Dice 손실을 적용하고 희소 영역 손실은 float32로 계산했다. 양성·정상 각 8장 균형 배치, 384px 입력, 96px 마스크, 30 epoch다. 개발 이미지 Macro-F1과 마스크 IoU의 평균으로 checkpoint를 선택했다. 사진 점수 기준은 별도 정상 calibration 10장의 95백분위다.

| 동일 154장, 같은 fold 비교 | 이전 v3 | 이번 v4 |
|---|---:|---:|
| 실제 누락 검출 | {old['hits']}/{old['missing']} ({100*old['hits']/old['missing']:.2f}%) | {new['hits']}/{new['missing']} ({100*new['hits']/new['missing']:.2f}%) |
| 정상 오경보 | {old['false_alarms']}/{old['normal']} ({100*old['false_alarms']/old['normal']:.2f}%) | {new['false_alarms']}/{new['normal']} ({100*new['false_alarms']/new['normal']:.2f}%) |
| 이진 Macro-F1 | {old['macro_f1']:.4f} | {new['macro_f1']:.4f} |
| 누락 위치 평균 IoU, 기준 확률 0.5 | {lego['previous_missing_iou']:.4f} | {lego['current_missing_iou']:.4f} |

오경보는 줄었으나 누락을 더 많이 놓쳤다. **종합적인 개선으로 채택하지 않는다.** 위치 IoU도 매우 낮아 정상/오류 위치를 3D·AR에 안내할 수준이 아니다. 예측은 `source=model`, `status=uncertain`, `can_advance=false`다. 원래 누락 검출이 더 높았던 v3도 삭제하거나 덮어쓰지 않았다.

이 결과는 여러 번 살펴본 연구 평가셋에서 서로 다른 6개 모델의 결과를 합친 OOF다. 단일 배포 모델의 독립 실물 시험 성능으로 해석하지 않는다. 참조·손실·선택 기준·epoch를 함께 바꿨으므로 각 변화의 효과를 따로 분리한 실험도 아니다. 같은 실물의 여러 각도가 있을 수 있으며 사진 수는 독립 조립 횟수가 아니다.

가능한 남은 원인은 작은 누락, 다른 작품 구조, 정상 참조와 검사 사진의 위치/시점 차이다. 이번 모델은 같은 위치의 특징을 비교하지만 3D 자세 정렬을 수행하지 않는다. 앞으로 학습할 후보는 객체 영역을 기준으로 한 전처리와 자세에 덜 민감한 국소 대응이다. 이번 시험 수치를 보고 임계값을 다시 조정하지 않았다.

## 종이접기: 오류 정답 없이 재사용 가능한 특징 학습

완성 사진의 기존 fit **3,303장만** 자기지도 학습에 넣었다. 개발 572장과 재사용 평가 930장은 encoder 학습에 넣지 않았으며 작품 model_id로 분리했다. ImageNet ResNet18에서 시작해 같은 사진의 약한 회전·이동·색 변화 두 뷰를 만들었다. 변화된 이미지를 실제 오접기 정답으로 라벨링하지 않는다.

[VICReg 논문](https://arxiv.org/abs/2105.04906)의 두 뷰 일치·분산·공분산 손실을 참고한 소규모 구현이다. 공식 대규모 실험을 재현했다는 뜻이 아니다. batch 64, 256px, 20 epoch로 학습하고 5/10/20 epoch 후보를 개발 자료에서 선택했다. **encoder 손실에는 형태/오류 라벨을 넣지 않았지만, checkpoint 선택용 특징 품질 검사에는 기존 형태 라벨을 사용했다.**

특징 품질 검사는 세 encoder 모두 동일한 방식이다. 학습 사진의 특징 3,303개 중 유사한 10개를 골라 형태 라벨을 가중 투표하는 고정 kNN 검사(k=10, temperature=0.1)를 사용했다. 별도의 신경망 분류층을 추가 학습하지 않았다.

| 동일 kNN 특징 검사, 평가 930장 | 형태 정확도 | 형태 Macro-F1 |
|---|---:|---:|
{rows}

개발셋이 선택한 자기지도 checkpoint는 **{origami['selected_epoch']} epoch**다. 자기지도 특징의 평가 Macro-F1은 ImageNet 초기 특징보다 {comparison}. 기존 v2 지도학습 특징보다도 {previous}. 이 표는 기존 v2의 분류층을 사용하는 46.67% 정확도와 평가 방식이 다르므로 그 수치와 바로 비교하면 안 된다.

**이것은 특징 품질의 간접 검사이며 실제 오접기 정확도가 아니다.** 선택 작품에서 실제 오류 판정에 도움이 되는지는 아직 측정하지 못했다. 실제 오접기 정답이 없으므로 `fold_error_source=unavailable`, `fold_error_score=null`을 유지한다. 새 특징 가중치는 나중에 실제 정답 자료를 확보했을 때 초기화 후보로 사용한다. 이전 지도학습 특징도 비교 후보로 보존한다.

## 가중치 사용과 실행

프로젝트 루트에서 기존 프로젝트 전용 GPU 환경을 사용한다. 전역 Python·계정·관련 없는 PC 파일은 변경하지 않았다.

```powershell
# 자기지도 특징 512차원 계산. 오접기 판정은 반환하지 않음
.\\.venv-gpu\\Scripts\\python.exe research\\pretraining_v4\\predict.py origami .\\photo.jpg
# 실제 누락 연구 점수: 동일 단계의 정상 참조를 별도로 제공
.\\.venv-gpu\\Scripts\\python.exe research\\pretraining_v4\\predict.py lego .\\photo.jpg --reference .\\normal.jpg --category Bird
# 원본 자료가 있는 프로젝트에서 저장 모델·분할·개인정보 검사
.\\.venv-gpu\\Scripts\\python.exe research\\pretraining_v4\\verify.py
```

`photo.jpg`와 `normal.jpg`는 사용자가 준비할 입력 예시이며 프로젝트에 해당 사진이 있다고 가정하지 않는다. 레고는 현재 연구 6개 범주(Bird, Elephant, Parrot, Pig, Scorpion, Unicorn)만 지원한다. 범주명을 임의 작품에 붙여 승인하지 않는다. 정상 참조 선택이 달라지면 점수도 달라진다. 비교 표는 기록된 자동 검색 참조를 사용한 결과다.

종이접기 가중치는 `research/pretraining_v4/results/origami/encoder.pt`의 `encoder` state dict에 있고 `common.encoder()`에 불러올 수 있다. 특징 차원은 512다. 레고 가중치는 `results/lego/<범주>.pt`의 `state`이며 `common.ReferenceMask()`와 호환된다. 사전학습 후보이지 완성된 오류 승인기가 아니다.

학습 명령은 `train_lego.py`, `train_origami.py`다. 원본 데이터·기존 split·참조 검색 목록·초기 가중치가 별도로 필요하다. 이미 완료된 결과가 있으면 덮어쓰기를 거부한다. 새 실험은 새 버전에서 수행하고, 학습/개발/시험 분할과 방법을 먼저 기록한다. **이 회차는 학습을 완료하고 종료하며 무기한 백그라운드 작업을 남기지 않는다.**

## 검사와 개인정보

`research/pretraining_v4/verification.json`에 저장 모델 재추론, v3 fold 동일성, 작품 ID 분리, 과거 파일 해시 보존, CUDA gradient와 실제 encoder 가중치 변경을 기록했다. 레고 평가 사진 154장 전체의 점수·마스크와 종이접기 평가 930장의 자기지도 특징 검사 예측을 재현했다. 실제 추론 함수도 레고 정상/누락 12건과 종이접기 특징 출력으로 검사했다. 검증 통과는 충분한 판정 성능을 뜻하지 않는다.

외부 학습/실험 추적 서비스와 개인정보 제출을 사용하지 않았다. 원본 이미지의 EXIF·사용자명·PC 이름·개인 경로를 checkpoint에 저장하지 않는다. 가중치는 tensor state dict와 연구 설정으로 저장한다. 새 텍스트/로그/checkpoint 메타데이터의 알려진 로컬 식별자 검사는 0건이다. 알려지지 않은 모든 개인정보나 PC 전체를 검사했다는 의미는 아니다.

`python research/pretraining_v4/release.py`는 로컬 `dist/pretraining-v4-release.zip`과 `dist/privacy-pretraining-v4-report.json`을 만든다. 원본 사진·영상·로그·환경·자격증명·Git 이력은 제외하고 업로드하지 않는다. 공개 ZIP의 학습·전체 검증 명령은 따로 준비한 원본 자료와 과거 실험 파일을 필요로 하며, 추론은 별도 입력 사진으로 실행할 수 있다.

## 자료 출처와 이용조건

레고는 [MAD-Real 공식 자료](https://github.com/EricLee0224/PAD), 데이터 CC BY-NC-SA 4.0이다. 종이접기는 [Structural Origami Image Dataset](https://zenodo.org/records/20526453), 배포자 표기 CC BY 4.0이며 개별 원 사진 권리를 독립 검증한 것은 아니다. TorchVision BSD 고지를 함께 보관한다. 원본을 ZIP에서 제외했다고 자료·가중치의 이용조건이 없어지지는 않는다. 상세 출처·사용 범위는 `research/pretraining_v4/source-notes.json`에 있다.
'''
    (R.parent/'docs/pretraining-v4.md').write_text(text,encoding='utf-8')
    print('Wrote completed pretraining report')
if __name__=='__main__':main()
